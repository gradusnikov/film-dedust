//! Shared library for `film-dedust` CLI and `film-dedust-gui`.
pub mod heal;
pub mod mask_contrast;
pub mod negative;
pub mod raw_scan;

use anyhow::{Context, Result};
use image::{ImageBuffer, Luma, Rgb};
use std::path::{Path, PathBuf};

/// Discovers a bundled `film-dust` model pack beside the running executable
/// (`<exe_dir>/models/r26-dual-v7`, `models/r24-scratch-clump`, `models/r22-dual`,
/// `model`, or `pack`).
pub fn default_model_dir() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    let dir = exe.parent()?;
    for rel in [
        "models/r26-dual-v7",
        "models/r24-scratch-clump",
        "models/r22-dual",
        "model",
        "pack",
    ] {
        let cand = dir.join(rel);
        if cand.join("dust-model.json").is_file() {
            return Some(cand);
        }
    }
    None
}

/// Converts raw 16-bit scanner samples (1 or 3 channels) into interleaved linear `[0, 1]` RGB.
pub fn samples_to_linear_rgb(samples: &[u16], channels: usize) -> Result<Vec<[f32; 3]>> {
    match channels {
        1 => Ok(samples
            .iter()
            .map(|&v| {
                let f = f32::from(v) / 65535.0;
                [f, f, f]
            })
            .collect()),
        3 => Ok(samples
            .as_chunks::<3>()
            .0
            .iter()
            .map(|c| {
                [
                    f32::from(c[0]) / 65535.0,
                    f32::from(c[1]) / 65535.0,
                    f32::from(c[2]) / 65535.0,
                ]
            })
            .collect()),
        other => anyhow::bail!("unsupported channel count {other}"),
    }
}

pub fn write_linear_u16_tiff(
    path: &Path,
    rgb: &[[f32; 3]],
    w: usize,
    h: usize,
    gray: bool,
) -> Result<()> {
    if gray {
        let buf: Vec<u16> = rgb
            .iter()
            .map(|p| (p[1].clamp(0.0, 1.0) * 65535.0).round() as u16)
            .collect();
        let img = ImageBuffer::<Luma<u16>, Vec<u16>>::from_raw(w as u32, h as u32, buf)
            .context("building 16-bit grayscale TIFF")?;
        img.save(path)?;
    } else {
        let mut buf = Vec::with_capacity(w * h * 3);
        for p in rgb {
            for &v in p {
                buf.push((v.clamp(0.0, 1.0) * 65535.0).round() as u16);
            }
        }
        let img = ImageBuffer::<Rgb<u16>, Vec<u16>>::from_raw(w as u32, h as u32, buf)
            .context("building 16-bit RGB TIFF")?;
        img.save(path)?;
    }
    Ok(())
}

pub fn write_positive(
    path: &Path,
    pos: &[[f32; 3]],
    w: usize,
    h: usize,
    jpeg_q: u8,
) -> Result<()> {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if ext == "tif" || ext == "tiff" {
        let mut buf = Vec::with_capacity(w * h * 3);
        for p in pos {
            for &v in p {
                buf.push((v.clamp(0.0, 1.0) * 65535.0).round() as u16);
            }
        }
        let img = ImageBuffer::<Rgb<u16>, Vec<u16>>::from_raw(w as u32, h as u32, buf)
            .context("building 16-bit positive TIFF")?;
        img.save(path)?;
        return Ok(());
    }
    let mut buf = Vec::with_capacity(w * h * 3);
    for p in pos {
        for &v in p {
            buf.push((v.clamp(0.0, 1.0) * 255.0).round() as u8);
        }
    }
    let img = ImageBuffer::<Rgb<u8>, Vec<u8>>::from_raw(w as u32, h as u32, buf)
        .context("building 8-bit positive image")?;
    if ext == "jpg" || ext == "jpeg" {
        let mut f = std::fs::File::create(path)?;
        let mut enc = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut f, jpeg_q);
        enc.encode_image(&img)?;
    } else {
        img.save(path)?;
    }
    Ok(())
}

pub fn write_mask_png(path: &Path, mask: &[bool], w: usize, h: usize) -> Result<()> {
    let mut img = ImageBuffer::<Luma<u8>, Vec<u8>>::new(w as u32, h as u32);
    for (i, &m_on) in mask.iter().enumerate() {
        img.as_mut()[i] = if m_on { 255 } else { 0 };
    }
    img.save(path)
        .with_context(|| format!("writing mask {}", path.display()))?;
    Ok(())
}

/// Writes an 8-bit full-resolution human-in-the-loop training feedback PNG:
/// - `0`: untouched background (clean)
/// - `64`: AI-detected dust kept by user
/// - `128`: user-erased false positive (hard negative for fine-tuning)
/// - `255`: user-added missed defect (hard positive for fine-tuning)
pub fn write_feedback_png(
    path: &Path,
    base_mask: &[bool],
    user_edit: &[i8],
    w: usize,
    h: usize,
) -> Result<(usize, usize)> {
    let mut img = ImageBuffer::<Luma<u8>, Vec<u8>>::new(w as u32, h as u32);
    let mut erased_fp = 0usize;
    let mut added_fn = 0usize;
    for (i, dst) in img.as_mut().iter_mut().enumerate() {
        let e = user_edit[i];
        *dst = if e < 0 {
            erased_fp += 1;
            128
        } else if e > 0 {
            added_fn += 1;
            255
        } else if base_mask[i] {
            64
        } else {
            0
        };
    }
    img.save(path)
        .with_context(|| format!("writing feedback mask {}", path.display()))?;
    Ok((erased_fp, added_fn))
}

pub fn write_side_by_side(
    path: &Path,
    left: &[[f32; 3]],
    right: &[[f32; 3]],
    w: usize,
    h: usize,
    jpeg_q: u8,
) -> Result<()> {
    let scale = if w > 1600 { 1600.0 / w as f32 } else { 1.0 };
    let sw = ((w as f32) * scale).round() as usize;
    let sh = ((h as f32) * scale).round() as usize;
    let mut out = ImageBuffer::<Rgb<u8>, Vec<u8>>::new((sw * 2 + 4) as u32, sh as u32);
    for y in 0..sh {
        let sy = ((y as f32) / scale).min((h - 1) as f32) as usize;
        for x in 0..sw {
            let sx = ((x as f32) / scale).min((w - 1) as f32) as usize;
            let pl = left[sy * w + sx];
            let pr = right[sy * w + sx];
            out.put_pixel(
                x as u32,
                y as u32,
                Rgb([
                    (pl[0].clamp(0.0, 1.0) * 255.0).round() as u8,
                    (pl[1].clamp(0.0, 1.0) * 255.0).round() as u8,
                    (pl[2].clamp(0.0, 1.0) * 255.0).round() as u8,
                ]),
            );
            out.put_pixel(
                (sw + 4 + x) as u32,
                y as u32,
                Rgb([
                    (pr[0].clamp(0.0, 1.0) * 255.0).round() as u8,
                    (pr[1].clamp(0.0, 1.0) * 255.0).round() as u8,
                    (pr[2].clamp(0.0, 1.0) * 255.0).round() as u8,
                ]),
            );
        }
    }
    let mut f = std::fs::File::create(path)?;
    let mut enc = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut f, jpeg_q);
    enc.encode_image(&out)?;
    Ok(())
}
