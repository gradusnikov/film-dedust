//! Optional grouped-v1 second stage, applied after v8 dilation and before manual edits.
mod features;
mod geometry;

use anyhow::{Context, Result, ensure};
use film_dust::runtime;
use ort::{session::Session, value::TensorRef};
use rayon::prelude::*;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum Mode {
    #[default]
    Off,
    Balanced,
    Conservative,
}

impl Mode {
    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::Balanced => "Balanced · 0.975",
            Self::Conservative => "Conservative · 0.985",
        }
    }
    pub fn cutoff(self) -> Option<f32> {
        match self {
            Self::Off => None,
            Self::Balanced => Some(0.975),
            Self::Conservative => Some(0.985),
        }
    }
}

pub const PACK: &str = "grouped-v1";
pub fn bundled_dir() -> Result<PathBuf> {
    Ok(std::env::current_exe()?
        .parent()
        .context("missing executable directory")?
        .join("models")
        .join(PACK))
}

struct Component {
    left: usize,
    top: usize,
    w: usize,
    h: usize,
    pixels: Vec<usize>,
}
impl Component {
    fn center(&self) -> (f32, f32) {
        (
            self.left as f32 + (self.w - 1) as f32 * 0.5,
            self.top as f32 + (self.h - 1) as f32 * 0.5,
        )
    }
    fn eligible(&self) -> bool {
        self.w.max(self.h) <= 96
    }
}

fn components(mask: &[bool], w: usize, h: usize) -> Vec<Component> {
    let mut pending = mask.to_vec();
    let mut parts = Vec::new();
    for start in 0..mask.len() {
        if !pending[start] {
            continue;
        }
        pending[start] = false;
        let mut pixels = vec![start];
        let (mut left, mut right, mut bottom) = (start % w, start % w, start / w);
        let mut i = 0;
        while i < pixels.len() {
            let (x, y) = (pixels[i] % w, pixels[i] / w);
            left = left.min(x);
            right = right.max(x);
            bottom = bottom.max(y);
            for row in y.saturating_sub(1)..=(y + 1).min(h - 1) {
                for col in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                    let j = row * w + col;
                    if pending[j] {
                        pending[j] = false;
                        pixels.push(j);
                    }
                }
            }
            i += 1;
        }
        parts.push(Component {
            left,
            top: start / w,
            w: right - left + 1,
            h: bottom - start / w + 1,
            pixels,
        });
    }
    parts
}

pub struct Refiner {
    encoder: Session,
    classifier: Session,
}

fn check_cancel(cancel: Option<&AtomicBool>) -> Result<()> {
    ensure!(
        !cancel.is_some_and(|c| c.load(Ordering::Relaxed)),
        "Refinement cancelled"
    );
    Ok(())
}

impl Refiner {
    pub fn load(dir: &Path, candidates: &[PathBuf], threads: Option<usize>) -> Result<Self> {
        let env = runtime::load(candidates)?;
        let load = |file: &str| {
            let path = dir.join(file);
            runtime::session(&env, &path, threads.unwrap_or(6)).with_context(|| {
                format!(
                    "Loading {}. Install the grouped-v1 refiner or select Off.",
                    path.display()
                )
            })
        };
        Ok(Self {
            encoder: load("encoder.onnx")?,
            classifier: load("refiner.onnx")?,
        })
    }

    /// The caller retains its unmodified detector confidence map for re-filtering.
    pub fn apply(
        &mut self,
        mode: Mode,
        samples: &[u16],
        size: (usize, usize),
        mask: &mut [bool],
        cancel: Option<&AtomicBool>,
    ) -> Result<usize> {
        let Some(cutoff) = mode.cutoff() else {
            return Ok(0);
        };
        let (w, h) = size;
        ensure!(
            w > 0
                && h > 0
                && w.checked_mul(h) == Some(mask.len())
                && (samples.len() == mask.len() || samples.len() == 3 * mask.len()),
            "Invalid scan dimensions"
        );
        check_cancel(cancel)?;
        let parts = components(mask, w, h);
        let active: Vec<_> = parts
            .iter()
            .enumerate()
            .filter(|(_, c)| c.eligible())
            .map(|(i, _)| i)
            .collect();
        if active.is_empty() {
            return Ok(0);
        }
        let channels = samples.len() / mask.len();
        let tone: Vec<f32> = samples
            .par_chunks_exact(channels)
            .map(|p| {
                let v = if channels == 1 {
                    p[0] as f32
                } else {
                    (p[0] as f32 + p[1] as f32 + p[2] as f32) / 3.0
                };
                -(v + 64.).ln()
            })
            .collect();
        let (image, iw, ih) = features::positive(&tone, w, h);
        let mut points = Vec::with_capacity(active.len() * 2);
        for &i in &active {
            let c = &parts[i];
            points.push(2. * ((c.left + c.w / 2) as f32 + 0.5) / w as f32 - 1.);
            points.push(2. * ((c.top + c.h / 2) as f32 + 0.5) / h as f32 - 1.);
        }
        check_cancel(cancel)?;
        let mut embeddings = run(
            &mut self.encoder,
            [1, 1, ih, iw],
            &image,
            [active.len(), 2],
            &points,
            active.len() * 768,
            cancel,
        )?;
        for v in &mut embeddings {
            *v = half::f16::from_f32(*v).to_f32();
        }
        let blurred = features::blur(&tone, w, h, 1.4);
        let index = geometry::Index::new(&parts);
        let mut scores = vec![0.; parts.len()];
        for (batch, indices) in active.chunks(96).enumerate() {
            check_cancel(cancel)?;
            let mut patches = vec![0.; indices.len() * 5 * 48 * 48];
            let mut features = vec![0.; indices.len() * 815];
            patches
                .par_chunks_mut(5 * 48 * 48)
                .zip(features.par_chunks_mut(815))
                .enumerate()
                .for_each(|(j, (patch, f))| {
                    let i = indices[j];
                    features::local(&tone, mask, w, h, &parts[i], patch, &mut f[..15]);
                    let offset = (batch * 96 + j) * 768;
                    f[15..783].copy_from_slice(&embeddings[offset..offset + 768]);
                    geometry::extract(&index, i, &blurred, mask, size, &mut f[783..]);
                });
            let p = run(
                &mut self.classifier,
                [indices.len(), 5, 48, 48],
                &patches,
                [indices.len(), 815],
                &features,
                indices.len(),
                cancel,
            )?;
            for (&i, score) in indices.iter().zip(p) {
                ensure!((0.0..=1.0).contains(&score), "Invalid refiner probability");
                scores[i] = score;
            }
        }
        check_cancel(cancel)?;
        let mut count = 0;
        for &i in &active {
            if scores[i] >= cutoff || (scores[i] >= 0.95 && index.supported(i, &scores)) {
                for &j in &parts[i].pixels {
                    mask[j] = false;
                }
                count += 1;
            }
        }
        Ok(count)
    }
}

fn run(
    session: &mut Session,
    s1: [usize; 4],
    a: &[f32],
    s2: [usize; 2],
    b: &[f32],
    len: usize,
    cancel: Option<&AtomicBool>,
) -> Result<Vec<f32>> {
    use runtime::failed;
    let data = runtime::guarded(cancel, |options| {
        let first = TensorRef::from_array_view((s1, a)).map_err(failed)?;
        let second = TensorRef::from_array_view((s2, b)).map_err(failed)?;
        let out = session
            .run_with_options(ort::inputs![first, second], options)
            .map_err(failed)?;
        let (_, v) = out[0].try_extract_tensor::<f32>().map_err(failed)?;
        Ok(v.to_vec())
    })?;
    ensure!(
        data.len() == len && data.iter().all(|v| v.is_finite()),
        "Invalid grouped-v1 model output"
    );
    Ok(data)
}

impl Mode {
    pub fn load_for(
        self,
        detector: &str,
        dir: Option<&Path>,
        runtime: &[PathBuf],
        threads: Option<usize>,
    ) -> Result<Option<Refiner>> {
        if self == Self::Off {
            return Ok(None);
        }
        ensure!(
            detector == "r35-balanced-v8",
            "Grouped refinement requires r35-balanced-v8. Choose that pack or select Off."
        );
        let path = match dir {
            Some(p) => p.to_owned(),
            None => bundled_dir()?,
        };
        Refiner::load(&path, runtime, threads).map(Some)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn disabled_needs_no_runtime_and_old_packs_fail_clearly() {
        assert!(
            Mode::Off
                .load_for("old", None, &[], None)
                .unwrap()
                .is_none()
        );
        assert!(Mode::Balanced.load_for("old", None, &[], None).is_err());
        assert_eq!(Mode::Balanced.cutoff(), Some(0.975));
        assert_eq!(Mode::Conservative.cutoff(), Some(0.985));
    }
    #[test]
    fn diagonal_components_and_size_guard() {
        let got = components(
            &[true, false, false, false, true, false, false, false, true],
            3,
            3,
        );
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].pixels, vec![0, 4, 8]);
        assert!(components(&[true; 96], 96, 1)[0].eligible());
        assert!(!components(&[true; 97], 97, 1)[0].eligible());
    }
    #[test]
    fn group_needs_another_anchor_and_a_span_of_64_pixels() {
        let mut line = vec![false; 100];
        for i in [3, 20, 45, 67] {
            line[i] = true;
        }
        let parts = components(&line, 100, 1);
        let index = geometry::Index::new(&parts);
        let scores = [0.951, 0.952, 0.953, 0.975];
        assert!(index.supported(0, &scores));
        assert!(!index.supported(3, &scores));
        assert!(!index.supported(0, &[0.95, 0.94, 0.95, 0.99]));
        line[67] = false;
        line[66] = true;
        let short = components(&line, 100, 1);
        assert!(!geometry::Index::new(&short).supported(0, &scores));
    }
    #[test]
    fn small_constant_frame_has_finite_features() {
        let mut mask = vec![false; 20];
        mask[0] = true;
        let parts = components(&mask, 4, 5);
        let tone = vec![-3.; 20];
        let (image, w, h) = features::positive(&tone, 4, 5);
        assert_eq!(image.len(), w * h);
        assert!(image.iter().all(|&x| x == 0.));
        let mut patch = vec![0.; 5 * 48 * 48];
        let mut f = [0.; 15];
        features::local(&tone, &mask, 4, 5, &parts[0], &mut patch, &mut f);
        assert!(patch.iter().chain(f.iter()).all(|v| v.is_finite()));
        assert_eq!(patch[48 * 48 + 24 * 48 + 24], 1.);
    }
}
