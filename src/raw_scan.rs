//! Unified linear negative scan reader supporting:
//! - 16-bit linear scanner TIFFs and SilverFast LinearRaw DNGs (via `film_dust::scanner`)
//! - Camera RAW scans — Canon `.CR2` / `.CR3`, Nikon `.NEF`, Sony `.ARW`, Fujifilm `.RAF`,
//!   Olympus `.ORF`, Panasonic `.RW2`, Pentax `.PEF`, Samsung `.SRW`, Phase One `.IIQ`, and
//!   Bayer `.DNG` (via `rawler` linear PPG/X-Trans demosaicing without sRGB gamma).
use anyhow::{Context, Result, bail};
use film_dust::{intensity, scanner};
use rawler::imgop::develop::{Intermediate, ProcessingStep, RawDevelop};
use std::path::Path;

pub const SUPPORTED_EXTENSIONS: &[&str] = &[
    "tif", "tiff", "dng", "cr2", "cr3", "nef", "arw", "raf", "orf", "rw2", "pef", "srw", "iiq",
];

pub fn is_supported_scan_file(path: &Path) -> bool {
    path.is_file()
        && path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|ext| {
                let low = ext.to_ascii_lowercase();
                SUPPORTED_EXTENSIONS.contains(&low.as_str())
            })
}

pub struct LinearScan {
    pub width: usize,
    pub height: usize,
    pub channels: usize,
    pub samples: Vec<u16>,
    pub luma: Vec<f32>,
    pub raw_rgb: Vec<[f32; 3]>,
}

/// Reads either a 16-bit linear TIFF/LinearRaw DNG or a camera RAW file (such as Canon `.CR2`)
/// into normalized linear `[0, 1]` RGB + luma + 16-bit samples.
pub fn read_scan(path: &Path, assume_linear: bool) -> Result<LinearScan> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    let policy = if assume_linear {
        scanner::Policy::AssumeLinearNegative
    } else {
        scanner::Policy::Contract
    };

    match ext.as_str() {
        "tif" | "tiff" => read_scanner_tiff(path, policy),
        "dng" => read_scanner_tiff(path, policy).or_else(|_| read_camera_raw(path)),
        "cr2" | "cr3" | "nef" | "arw" | "raf" | "orf" | "rw2" | "pef" | "srw" | "iiq" => {
            read_camera_raw(path)
        }
        _ => read_scanner_tiff(path, policy).or_else(|_| read_camera_raw(path)),
    }
}

fn read_scanner_tiff(path: &Path, policy: scanner::Policy) -> Result<LinearScan> {
    let scan = scanner::read(path, policy)
        .with_context(|| format!("reading linear scan {}", path.display()))?;
    let width = scan.width as usize;
    let height = scan.height as usize;
    let luma = intensity::from_samples(&scan.samples, scan.channels)
        .context("computing 1-channel intensity")?;
    let raw_rgb = crate::samples_to_linear_rgb(&scan.samples, scan.channels)?;
    Ok(LinearScan {
        width,
        height,
        channels: scan.channels,
        samples: scan.samples,
        luma,
        raw_rgb,
    })
}

fn read_camera_raw(path: &Path) -> Result<LinearScan> {
    let raw = rawler::decode_file(path)
        .map_err(|e| anyhow::anyhow!("decoding camera RAW {}: {e}", path.display()))?;

    // Linear development pipeline: black/white rescaling, PPG/X-Trans demosaic, active/default
    // sensor crop, camera WB + D65 linear-sRGB matrix, intentionally omitting sRGB gamma so
    // the output stays in physical linear transmission space.
    let dev = RawDevelop::new_with(&[
        ProcessingStep::Rescale,
        ProcessingStep::Demosaic,
        ProcessingStep::FujiRotate,
        ProcessingStep::CropActiveArea,
        ProcessingStep::WhiteBalance,
        ProcessingStep::Calibrate,
        ProcessingStep::CropDefault,
    ]);
    let inter = dev
        .develop_intermediate(&raw)
        .map_err(|e| anyhow::anyhow!("developing linear RAW {}: {e}", path.display()))?;

    let (mut w, mut h, channels, mut rgb) = match inter {
        Intermediate::ThreeColor(img) => {
            let dim = img.dim();
            let data: Vec<[f32; 3]> = img
                .pixels()
                .iter()
                .map(|p| [p[0].clamp(0.0, 1.0), p[1].clamp(0.0, 1.0), p[2].clamp(0.0, 1.0)])
                .collect();
            (dim.w, dim.h, 3usize, data)
        }
        Intermediate::Monochrome(img) => {
            let dim = img.dim();
            let data: Vec<[f32; 3]> = img
                .pixels()
                .iter()
                .map(|&v| {
                    let c = v.clamp(0.0, 1.0);
                    [c, c, c]
                })
                .collect();
            (dim.w, dim.h, 1usize, data)
        }
        Intermediate::FourColor(img) => {
            let dim = img.dim();
            let data: Vec<[f32; 3]> = img
                .pixels()
                .iter()
                .map(|p| [p[0].clamp(0.0, 1.0), p[1].clamp(0.0, 1.0), p[2].clamp(0.0, 1.0)])
                .collect();
            (dim.w, dim.h, 3usize, data)
        }
    };

    if w == 0 || h == 0 {
        bail!("camera RAW {} decoded to empty dimensions", path.display());
    }

    // Apply EXIF orientation (flip before transpose, per rawler::Orientation::to_flips).
    let (transpose, flip_x, flip_y) = raw.orientation.to_flips();
    if transpose || flip_x || flip_y {
        let (nw, nh) = if transpose { (h, w) } else { (w, h) };
        let mut oriented = vec![[0.0f32; 3]; nw * nh];
        for y in 0..h {
            let fy = if flip_y { h - 1 - y } else { y };
            let row = y * w;
            for x in 0..w {
                let fx = if flip_x { w - 1 - x } else { x };
                let (dx, dy) = if transpose { (fy, fx) } else { (fx, fy) };
                oriented[dy * nw + dx] = rgb[row + x];
            }
        }
        w = nw;
        h = nh;
        rgb = oriented;
    }

    // Match RAWmakase's camera exposure normalization: scale conservatively exposed
    // camera RAW scans so the 99.5th percentile film base sits near 0.85 in its
    // brightest channel (capped to [1.0, 8.0] so already-bright scans are never
    // attenuated). The brightest channel, not the mean: a colour negative's orange mask
    // lets through far more red than green or blue, and a gain set by the mean pushed
    // red past 1.0 over the thinnest film, clipping the shadows' red (6.7% of a Fuji 200
    // camera scan), which casts every converted dark grey.
    let mut lum_sample: Vec<f32> = rgb
        .iter()
        .step_by(((w * h) / 65_536).max(1))
        .map(|p| p[0].max(p[1]).max(p[2]))
        .filter(|&v| v > 1e-4)
        .collect();
    if lum_sample.len() >= 64 {
        let idx = ((lum_sample.len() as f32) * 0.995) as usize;
        let idx = idx.min(lum_sample.len() - 1);
        let p995 = *lum_sample.select_nth_unstable_by(idx, f32::total_cmp).1;
        if p995 > 1e-4 && p995 < 0.85 {
            let gain = (0.85 / p995).clamp(1.0, 8.0);
            for p in &mut rgb {
                p[0] = (p[0] * gain).min(1.0);
                p[1] = (p[1] * gain).min(1.0);
                p[2] = (p[2] * gain).min(1.0);
            }
        }
    }

    let luma: Vec<f32> = rgb
        .iter()
        .map(|p| (p[0] + p[1] + p[2]) * (1.0 / 3.0))
        .collect();

    let samples: Vec<u16> = if channels == 1 {
        luma.iter()
            .map(|&v| (v.clamp(0.0, 1.0) * 65535.0).round() as u16)
            .collect()
    } else {
        let mut out = Vec::with_capacity(w * h * 3);
        for p in &rgb {
            out.push((p[0].clamp(0.0, 1.0) * 65535.0).round() as u16);
            out.push((p[1].clamp(0.0, 1.0) * 65535.0).round() as u16);
            out.push((p[2].clamp(0.0, 1.0) * 65535.0).round() as u16);
        }
        out
    };

    Ok(LinearScan {
        width: w,
        height: h,
        channels,
        samples,
        luma,
        raw_rgb: rgb,
    })
}
