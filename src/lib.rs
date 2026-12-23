//! Shared library for `film-dedust` CLI and `film-dedust-gui`.
pub mod feedback;
pub mod heal;
pub mod icc;
pub mod mask_contrast;
pub mod negative;
pub mod raw_scan;
pub mod refiner;

use anyhow::{Context, Result};
use image::{ExtendedColorType, ImageBuffer, ImageEncoder, Luma, Rgb};
use std::path::{Path, PathBuf};

/// Prefer the bundled r35 pack and fall back to older installations.
pub fn default_model_dir() -> Option<PathBuf> {
    bundled_model_dir(std::env::current_exe().ok()?.parent()?)
}

fn bundled_model_dir(dir: &Path) -> Option<PathBuf> {
    for rel in [
        "models/r35-balanced-v8",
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

/// Writes a healed (or untouched) negative as a 16-bit TIFF of its linear samples, with
/// an ICC profile that says so ([`icc::linear_srgb`], [`icc::linear_gray`] for `gray`):
/// without one, converters read the samples as sRGB-encoded.
pub fn write_linear_u16_tiff(
    path: &Path,
    rgb: &[[f32; 3]],
    w: usize,
    h: usize,
    gray: bool,
) -> Result<()> {
    let quantize = |v: f32| (v.clamp(0.0, 1.0) * 65535.0).round() as u16;
    let (samples, color, profile): (Vec<u16>, _, _) = if gray {
        (
            rgb.iter().map(|p| quantize(p[1])).collect(),
            ExtendedColorType::L16,
            icc::linear_gray(),
        )
    } else {
        (
            rgb.iter().flat_map(|p| p.map(quantize)).collect(),
            ExtendedColorType::Rgb16,
            icc::linear_srgb(),
        )
    };
    let file =
        std::fs::File::create(path).with_context(|| format!("creating {}", path.display()))?;
    let mut encoder = image::codecs::tiff::TiffEncoder::new(std::io::BufWriter::new(file));
    encoder
        .set_icc_profile(profile)
        .context("embedding the linear ICC profile")?;
    let bytes: Vec<u8> = samples.iter().flat_map(|v| v.to_ne_bytes()).collect();
    encoder
        .write_image(&bytes, w as u32, h as u32, color)
        .with_context(|| format!("writing {}", path.display()))?;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefer_v8_and_keep_v7_as_fallback() {
        let root = tempfile::tempdir().unwrap();
        let dir = root.path();
        assert_eq!(bundled_model_dir(dir), None);
        for pack in ["r26-dual-v7", "r35-balanced-v8"] {
            let path = dir.join("models").join(pack);
            std::fs::create_dir_all(&path).unwrap();
            std::fs::write(path.join("dust-model.json"), "{}").unwrap();
            assert_eq!(bundled_model_dir(dir), Some(path));
        }
    }

    /// A healed negative TIFF keeps its samples and carries the linear profile: sRGB
    /// primaries for colour, grey for black & white.
    #[test]
    fn a_linear_tiff_carries_its_linear_profile() {
        use image::ImageDecoder;
        let dir = tempfile::tempdir().unwrap();
        let rgb = [[0.0, 0.5, 1.0], [0.25, 0.75, 0.125]];
        for (gray, profile) in [(false, icc::linear_srgb()), (true, icc::linear_gray())] {
            let path = dir.path().join(format!("healed-{gray}.tif"));
            write_linear_u16_tiff(&path, &rgb, 2, 1, gray).unwrap();
            let file = std::io::BufReader::new(std::fs::File::open(&path).unwrap());
            let mut decoder = image::codecs::tiff::TiffDecoder::new(file).unwrap();
            assert_eq!(decoder.icc_profile().unwrap(), Some(profile), "gray {gray}");
            let img = image::open(&path).unwrap();
            match gray {
                false => assert_eq!(
                    img.to_rgb16().into_raw(),
                    [0, 32768, 65535, 16384, 49151, 8192]
                ),
                true => assert_eq!(img.to_luma16().into_raw(), [32768, 49151]),
            }
        }
    }
}
