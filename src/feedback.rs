//! Lossless training feedback. One RGB pixel retains the prediction, the
//! corrected result, and the last brush action, even for a no-op stroke.
use anyhow::{Context, Result, ensure};
use image::RgbImage;
use serde_json::json;
use std::io::{BufWriter, Write};
use std::path::Path;
use tempfile::NamedTempFile;

#[derive(Clone, Debug)]
pub struct Detection {
    pub model_pack: String,
    pub manifest_sha256: String,
    pub sensitivity: f32,
    pub contrast_filter: bool,
    pub dilation: usize,
    pub refiner: crate::refiner::Mode,
    pub protected: usize,
}

#[derive(Default, Debug, PartialEq, Eq, Clone, Copy)]
pub struct Counts {
    pub erased: usize,
    pub added: usize,
    pub brushed: usize,
}

pub fn corrected(base: bool, action: i8) -> bool {
    if action == 0 { base } else { action > 0 }
}

impl Counts {
    fn record(&mut self, base: bool, action: i8) {
        self.brushed += usize::from(action != 0);
        self.erased += usize::from(base && action < 0);
        self.added += usize::from(!base && action > 0);
    }

    pub fn update(&mut self, base: bool, previous: i8, next: i8) {
        if previous == next {
            return;
        }
        self.brushed -= usize::from(previous != 0);
        self.erased -= usize::from(base && previous < 0);
        self.added -= usize::from(!base && previous > 0);
        self.record(base, next);
    }

    pub fn from_mask(base: &[bool], edits: &[i8]) -> Self {
        let mut counts = Self::default();
        for (&b, &e) in base.iter().zip(edits) {
            counts.record(b, e);
        }
        counts
    }
}

pub fn save(
    path: &Path,
    source: &Path,
    detection: &Detection,
    base: &[bool],
    edits: &[i8],
    width: usize,
    height: usize,
) -> Result<Counts> {
    ensure!(
        width > 0
            && height > 0
            && width.checked_mul(height) == Some(base.len())
            && edits.len() == base.len(),
        "feedback dimensions do not match the prediction and brush masks"
    );
    ensure!(
        path.extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("png")),
        "choose a .png filename for training feedback"
    );
    let source = std::path::absolute(source).context("resolving the source scan path")?;
    let source_path = source
        .to_str()
        .context("the source scan path cannot be stored as Unicode in feedback JSON")?;
    let mut image = RgbImage::new(width.try_into()?, height.try_into()?);
    let mut counts = Counts::default();
    let mut original = 0usize;
    for ((pixel, &b), &e) in image.pixels_mut().zip(base).zip(edits) {
        counts.record(b, e);
        original += usize::from(b);
        *pixel = image::Rgb([
            u8::from(b) * 255,
            u8::from(corrected(b, e)) * 255,
            if e < 0 {
                128
            } else if e > 0 {
                255
            } else {
                0
            },
        ]);
    }
    let metadata = json!({
        "format": "film-dedust-feedback", "version": 2,
        "source": source.file_name().unwrap_or_default().to_string_lossy(),
        "source_path": source_path,
        "width": width, "height": height,
        "model_pack": detection.model_pack,
        "manifest_sha256": detection.manifest_sha256,
        "sensitivity": detection.sensitivity, "contrast_filter": detection.contrast_filter,
        "dilation": detection.dilation,
        "refiner": detection.refiner.cutoff().map(|cutoff| json!({
            "pack": crate::refiner::PACK,
            "cutoff": cutoff,
            "protected_components": detection.protected,
        })),
        "original_mask_pixels": original,
        "corrected_mask_pixels": original - counts.erased + counts.added,
        "erased_fp_pixels": counts.erased, "added_fn_pixels": counts.added,
        "brushed_pixels": counts.brushed,
        "channels": {
            "red": {"name": "original_ai_mask", "0": "clean", "255": "dust"},
            "green": {"name": "corrected_mask", "0": "clean", "255": "dust"},
            "blue": {"name": "last_brush_action", "0": "untouched", "128": "erase", "255": "add"}
        }
    });
    let sidecar = path.with_extension("json");
    ensure!(!sidecar.is_dir(), "{} is a directory", sidecar.display());
    let parent = path.parent().unwrap_or(Path::new("."));
    // Stage both files before replacing either previous export.
    let mut png = NamedTempFile::new_in(parent)?;
    let mut meta = NamedTempFile::new_in(parent)?;
    {
        let mut writer = BufWriter::new(&mut png);
        image.write_to(&mut writer, image::ImageFormat::Png)?;
        writer.flush()?;
    }
    serde_json::to_writer_pretty(&mut meta, &metadata)?;
    writeln!(meta)?;
    png.persist(path)
        .with_context(|| format!("saving {}", path.display()))?;
    meta.persist(&sidecar)
        .with_context(|| format!("saving {}", sidecar.display()))?;
    Ok(counts)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn example() -> Detection {
        Detection {
            model_pack: "pack X".into(),
            manifest_sha256: "hash".into(),
            sensitivity: 50.0,
            contrast_filter: true,
            dilation: 2,
            refiner: crate::refiner::Mode::Off,
            protected: 0,
        }
    }

    #[test]
    fn round_trip_including_no_op_strokes() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("frame.feedback.png");
        let base = [false, true, false, true, false, true];
        let edits = [0, 0, -1, -1, 1, 1];
        let counts = save(
            &path,
            Path::new("roll 2").join("scan ą.tif").as_path(),
            &example(),
            &base,
            &edits,
            3,
            2,
        )?;
        assert_eq!(
            counts,
            Counts {
                added: 1,
                erased: 1,
                brushed: 4
            }
        );
        let im = image::open(&path)?.into_rgb8();
        assert_eq!(im.dimensions(), (3, 2));
        let expect = [
            [0, 0, 0],
            [255, 255, 0],
            [0, 0, 128],
            [255, 0, 128],
            [0, 255, 255],
            [255, 255, 255],
        ];
        assert_eq!(im.pixels().map(|p| p.0).collect::<Vec<_>>(), expect);
        let doc: serde_json::Value =
            serde_json::from_slice(&std::fs::read(path.with_extension("json"))?)?;
        assert_eq!(doc["version"], 2);
        assert_eq!(doc["source"], "scan ą.tif");
        assert_eq!(
            Path::new(doc["source_path"].as_str().unwrap()),
            std::env::current_dir()?.join("roll 2").join("scan ą.tif")
        );
        assert_eq!(doc["original_mask_pixels"], 3);
        assert_eq!(doc["corrected_mask_pixels"], 3);
        assert_eq!(doc["erased_fp_pixels"], 1);
        assert_eq!(doc["added_fn_pixels"], 1);
        assert_eq!(doc["model_pack"], "pack X");
        Ok(())
    }

    #[test]
    fn records_refiner_with_original_mask_before_edits() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("refined.png");
        let mut detection = example();
        detection.refiner = crate::refiner::Mode::Balanced;
        detection.protected = 3;
        save(
            &path,
            Path::new("source.tif"),
            &detection,
            &[false, true],
            &[1, -1],
            2,
            1,
        )?;
        let doc: serde_json::Value =
            serde_json::from_slice(&std::fs::read(path.with_extension("json"))?)?;
        assert_eq!(doc["refiner"]["pack"], "grouped-v1");
        assert_eq!(doc["refiner"]["protected_components"], 3);
        assert_eq!(doc["refiner"]["cutoff"].as_f64().unwrap() as f32, 0.975);
        assert_eq!(
            image::open(path)?.into_rgb8().into_raw(),
            [0, 255, 255, 255, 0, 128]
        );
        Ok(())
    }

    #[test]
    fn same_filename_in_different_rolls_has_distinct_source_paths() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let reviews = dir.path().join("feedback");
        std::fs::create_dir(&reviews)?;
        for roll in ["roll A", "roll B"] {
            let source = dir.path().join(roll).join("Frame-0001.tif");
            let path = reviews.join(format!("{roll}.png"));
            save(&path, &source, &example(), &[true], &[0], 1, 1)?;
            let doc: serde_json::Value =
                serde_json::from_slice(&std::fs::read(path.with_extension("json"))?)?;
            assert_eq!(doc["source"], "Frame-0001.tif");
            assert_eq!(Path::new(doc["source_path"].as_str().unwrap()), source);
        }
        Ok(())
    }

    #[test]
    fn count_repeated_brush_passes_and_refilter() {
        let mut counts = Counts::default();
        let mut prev = 0;
        for action in [-1, -1, 1, -1, 0] {
            counts.update(true, prev, action);
            assert_eq!(counts, Counts::from_mask(&[true], &[action]));
            prev = action;
        }
        assert_eq!(
            Counts::from_mask(&[false, true], &[-1, 1]),
            Counts {
                brushed: 2,
                ..Counts::default()
            }
        );
    }

    #[test]
    fn rejects_inconsistent_feedback_before_writing() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("feedback.png");
        assert!(save(&path, Path::new("x"), &example(), &[true], &[], 1, 1).is_err());
        assert!(!path.exists());
        Ok(())
    }
}
