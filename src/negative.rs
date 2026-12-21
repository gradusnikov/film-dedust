//! Physically-based film negative-to-positive conversion (implanting RAWmakase's
//! log-density inversion model with automatic film-base / orange-mask removal,
//! auto-levels, and print S-curve).
use rayon::prelude::*;

const EPS: f32 = 1e-6;
const COLOR_GAMMA: f32 = 0.65;
const BW_GAMMA: f32 = 0.72;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FilmMode {
    Auto,
    Color,
    BlackWhite,
}

#[derive(Debug, Clone, Copy)]
pub struct ConvertOptions {
    pub film: FilmMode,
    /// Exposure shift in stops (default 0.0).
    pub exposure: f32,
    /// Print S-curve contrast strength (default 1.0).
    pub contrast: f32,
    /// Low-end black percentile (default 0.35%).
    pub black_pct: f32,
    /// High-end white percentile (default 99.65%).
    pub white_pct: f32,
    /// Rebate border margin fraction ignored when metering base & levels (default 0.06).
    pub border_margin: f32,
}

impl Default for ConvertOptions {
    fn default() -> Self {
        Self {
            film: FilmMode::Auto,
            exposure: 0.0,
            contrast: 1.0,
            black_pct: 0.35,
            white_pct: 99.65,
            border_margin: 0.06,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ConversionReport {
    pub is_bw: bool,
    pub base: [f32; 3],
    pub dmin: [f32; 3],
    pub dmax: [f32; 3],
}

/// Detects whether a linear RGB scan is monochrome (R ≈ G ≈ B across the interior,
/// or a B&W negative under a slightly tinted LED backlight with uniform chromaticity).
pub fn detect_is_bw(rgb: &[[f32; 3]], w: usize, h: usize, margin: f32) -> bool {
    let mx = ((w as f32) * margin) as usize;
    let my = ((h as f32) * margin) as usize;
    let step_x = ((w - 2 * mx) / 128).max(1);
    let step_y = ((h - 2 * my) / 128).max(1);
    let mut sum_chroma = 0.0f64;
    let mut sum_rg = 0.0f64;
    let mut sum_bg = 0.0f64;
    let mut sum_rg2 = 0.0f64;
    let mut sum_bg2 = 0.0f64;
    let mut count = 0usize;
    for y in (my..h - my).step_by(step_y) {
        for x in (mx..w - mx).step_by(step_x) {
            let p = rgb[y * w + x];
            let l = ((p[0] + p[1] + p[2]) / 3.0).max(1e-4);
            let rg = f64::from((p[0].max(1e-5) / p[1].max(1e-5)).ln());
            let bg = f64::from((p[2].max(1e-5) / p[1].max(1e-5)).ln());
            if l > 0.005 {
                sum_chroma += rg.abs() + bg.abs();
                sum_rg += rg;
                sum_bg += bg;
                sum_rg2 += rg * rg;
                sum_bg2 += bg * bg;
                count += 1;
            }
        }
    }
    if count == 0 {
        return true;
    }
    let n = count as f64;
    let mean_chroma = sum_chroma / n;
    if mean_chroma < 0.06 {
        return true;
    }
    // Camera-scanned B&W negatives under a slightly tinted LED backlight have mild uniform
    // chroma (< 0.28, far below C-41 orange mask) and near-zero chroma variation across pixels.
    let var_rg = (sum_rg2 / n - (sum_rg / n).powi(2)).max(0.0);
    let var_bg = (sum_bg2 / n - (sum_bg / n).powi(2)).max(0.0);
    let std_chroma = var_rg.sqrt() + var_bg.sqrt();
    mean_chroma < 0.28 && std_chroma < 0.045
}

/// Converts a linear negative transmission RGB buffer into an sRGB-ready `[0, 1]`
/// positive RGB buffer in parallel.
pub fn invert_negative(
    rgb: &[[f32; 3]],
    w: usize,
    h: usize,
    opts: ConvertOptions,
) -> (Vec<[f32; 3]>, ConversionReport) {
    let is_bw = match opts.film {
        FilmMode::Auto => detect_is_bw(rgb, w, h, opts.border_margin),
        FilmMode::BlackWhite => true,
        FilmMode::Color => false,
    };

    // Sample interior grid (excluding dark film rebate borders) to estimate film base & levels.
    let mx = ((w as f32) * opts.border_margin) as usize;
    let my = ((h as f32) * opts.border_margin) as usize;
    let step_x = ((w - 2 * mx) / 256).max(1);
    let step_y = ((h - 2 * my) / 256).max(1);

    let mut samples: [Vec<f32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    for y in (my..h.saturating_sub(my)).step_by(step_y) {
        for x in (mx..w.saturating_sub(mx)).step_by(step_x) {
            let p = rgb[y * w + x];
            // Skip pure-black scan border / dead rebate and clipped backlight
            if p[0] > 0.002 && p[1] > 0.002 && p[2] > 0.002 && p[0] < 0.985 && p[1] < 0.985 && p[2] < 0.985 {
                for c in 0..3 {
                    samples[c].push(p[c]);
                }
            }
        }
    }
    // Fallback if negative is very dense (e.g. thick B&W sky)
    if samples[0].len() < 100 {
        for s in &mut samples {
            s.clear();
        }
        for y in (my..h.saturating_sub(my)).step_by(step_y) {
            for x in (mx..w.saturating_sub(mx)).step_by(step_x) {
                let p = rgb[y * w + x];
                if p[1] > 1e-4 {
                    for c in 0..3 {
                        samples[c].push(p[c].max(EPS));
                    }
                }
            }
        }
    }

    // Film base = 99.5th percentile transmission (thinnest film = base + orange mask).
    let base: [f32; 3] = std::array::from_fn(|c| {
        if samples[c].is_empty() {
            return 1.0;
        }
        percentile(&mut samples[c], 99.5).max(1e-3)
    });

    // Compute density samples above base: d = log10(base / v)
    let mut dens: [Vec<f32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    if is_bw {
        let mut d_all = Vec::with_capacity(samples[0].len());
        for ((&r, &g), &b) in samples[0].iter().zip(&samples[1]).zip(&samples[2]) {
            let d = ((base[0] / r.max(EPS)).log10()
                + (base[1] / g.max(EPS)).log10()
                + (base[2] / b.max(EPS)).log10())
                / 3.0;
            d_all.push(d);
        }
        let lo = percentile(&mut d_all, opts.black_pct);
        let hi = percentile(&mut d_all, opts.white_pct).max(lo + 0.15);
        dens[0] = vec![lo, hi];
    } else {
        for c in 0..3 {
            let mut dc: Vec<f32> = samples[c]
                .iter()
                .map(|&v| (base[c] / v.max(EPS)).log10())
                .collect();
            let lo = percentile(&mut dc, opts.black_pct);
            let hi = percentile(&mut dc, opts.white_pct).max(lo + 0.15);
            dens[c] = vec![lo, hi];
        }
    }

    let (dmin, dmax) = if is_bw {
        let lo = dens[0][0];
        let hi = dens[0][1];
        ([lo; 3], [hi; 3])
    } else {
        (
            [dens[0][0], dens[1][0], dens[2][0]],
            [dens[0][1], dens[1][1], dens[2][1]],
        )
    };

    let log_base = base.map(f32::log2);
    let gamma = if is_bw { BW_GAMMA } else { COLOR_GAMMA };
    let slope = 1.0 / gamma;
    let black_l2 = dmin.map(|d| d * std::f32::consts::LOG2_10);
    let white_span: [f32; 3] = std::array::from_fn(|c| {
        ((dmax[c] - dmin[c]).max(0.15) * slope * std::f32::consts::LOG2_10).min(14.0)
    });
    let scale: [f32; 3] = std::array::from_fn(|c| {
        let w2 = f64::from(white_span[c]);
        (1.0 / (1.0 - (-w2).exp2())) as f32
    });
    let exp_gain = opts.exposure.exp2();
    let contrast = opts.contrast.clamp(0.4, 2.0);

    let out: Vec<[f32; 3]> = rgb
        .par_iter()
        .map(|&p| {
            let d_l2: [f32; 3] = std::array::from_fn(|c| log_base[c] - p[c].max(EPS).log2());
            let d = if is_bw {
                let m = (d_l2[0] + d_l2[1] + d_l2[2]) / 3.0;
                [m; 3]
            } else {
                d_l2
            };
            let lin: [f32; 3] = std::array::from_fn(|c| {
                let x = ((d[c] - black_l2[c]) * slope).clamp(-30.0, white_span[c] + 8.0);
                let e = ((x - white_span[c]).exp2() - (-white_span[c]).exp2()).max(0.0) * scale[c];
                // Soft filmic print highlight roll-off + exposure gain
                let g = e * exp_gain;
                let rolled = g / (1.0 + 0.12 * g);
                let srgb = linear_to_srgb(rolled.clamp(0.0, 1.0));
                print_scurve(srgb, contrast)
            });
            if is_bw {
                [lin[0]; 3]
            } else {
                lin
            }
        })
        .collect();

    (
        out,
        ConversionReport {
            is_bw,
            base,
            dmin,
            dmax,
        },
    )
}

#[inline]
fn linear_to_srgb(v: f32) -> f32 {
    if v <= 0.0031308 {
        12.92 * v
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }
}

/// Gentle photographic paper S-curve around mid-grey (0.5).
#[inline]
fn print_scurve(x: f32, strength: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    if (strength - 1.0).abs() < 1e-3 {
        // Default subtle paper toe/shoulder
        let s = x * x * (3.0 - 2.0 * x);
        return (0.78 * x + 0.22 * s).clamp(0.0, 1.0);
    }
    let s = x * x * (3.0 - 2.0 * x);
    let mix = ((strength - 0.6) * 0.55).clamp(0.0, 0.85);
    (x * (1.0 - mix) + s * mix).clamp(0.0, 1.0)
}

fn percentile(vals: &mut [f32], pct: f32) -> f32 {
    vals.sort_unstable_by(f32::total_cmp);
    let idx = (((vals.len() - 1) as f32) * (pct / 100.0)).round() as usize;
    vals[idx.min(vals.len() - 1)]
}
