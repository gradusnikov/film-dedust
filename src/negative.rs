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
    /// Optional user-picked linear RGB film base (sampled from the clear film rebate).
    /// When `None`, estimated automatically from the interior 99.5th percentile.
    pub film_base: Option<[f32; 3]>,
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
            film_base: None,
        }
    }
}

/// Samples the robust median linear RGB of an `(2*radius+1)^2` patch around `(cx, cy)`
/// for interactive film-base picking on a clear negative rebate.
pub fn sample_film_base(
    rgb: &[[f32; 3]],
    w: usize,
    h: usize,
    cx: usize,
    cy: usize,
    radius: usize,
) -> [f32; 3] {
    let x0 = cx.saturating_sub(radius);
    let x1 = (cx + radius + 1).min(w);
    let y0 = cy.saturating_sub(radius);
    let y1 = (cy + radius + 1).min(h);
    let mut ch: [Vec<f32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    for y in y0..y1 {
        let row = y * w;
        for x in x0..x1 {
            let p = rgb[row + x];
            for c in 0..3 {
                ch[c].push(p[c].max(1e-4));
            }
        }
    }
    std::array::from_fn(|c| {
        if ch[c].is_empty() {
            0.5
        } else {
            percentile(&mut ch[c], 50.0).max(1e-3)
        }
    })
}

/// Trims opaque black negative-holder borders (e.g. a 6×6 negative centered on a 3:2 camera
/// sensor) and bright unmasked backlight gaps from the metering rectangle before auto-levels.
fn detect_metering_rect(rgb: &[[f32; 3]], w: usize, h: usize, margin: f32) -> (usize, usize, usize, usize) {
    let mut mx = ((w as f32) * margin) as usize;
    let mut my = ((h as f32) * margin) as usize;
    if w < 32 || h < 32 {
        return (mx, my, w.saturating_sub(mx), h.saturating_sub(my));
    }

    // Coarse 90th-percentile luminance of the central 50% of the frame (guaranteed inside film).
    let mut center_lums = Vec::new();
    let cy0 = h / 4;
    let cy1 = (h * 3) / 4;
    let cx0 = w / 4;
    let cx1 = (w * 3) / 4;
    let sx = ((cx1 - cx0) / 64).max(1);
    let sy = ((cy1 - cy0) / 64).max(1);
    for y in (cy0..cy1).step_by(sy) {
        let row = y * w;
        for x in (cx0..cx1).step_by(sx) {
            let p = rgb[row + x];
            center_lums.push((p[0] + p[1] + p[2]) * (1.0 / 3.0));
        }
    }
    let ref_lum = if center_lums.is_empty() {
        0.5
    } else {
        percentile(&mut center_lums, 90.0).max(0.02)
    };
    let dark_holder_thr = ref_lum * 0.10;

    // Helper: 80th-percentile luminance of a column or row inside central span.
    let col_p80 = |x: usize| -> f32 {
        let mut v = Vec::with_capacity(64);
        let step = ((h * 3 / 4 - h / 4) / 64).max(1);
        for y in (h / 4..(h * 3) / 4).step_by(step) {
            let p = rgb[y * w + x];
            v.push((p[0] + p[1] + p[2]) * (1.0 / 3.0));
        }
        if v.is_empty() { 0.0 } else { percentile(&mut v, 80.0) }
    };
    let row_p80 = |y: usize| -> f32 {
        let mut v = Vec::with_capacity(64);
        let step = ((w * 3 / 4 - w / 4) / 64).max(1);
        let row = y * w;
        for x in (w / 4..(w * 3) / 4).step_by(step) {
            let p = rgb[row + x];
            v.push((p[0] + p[1] + p[2]) * (1.0 / 3.0));
        }
        if v.is_empty() { 0.0 } else { percentile(&mut v, 80.0) }
    };

    let max_trim_x = (w * 35) / 100;
    let max_trim_y = (h * 35) / 100;
    let step_x = (w / 256).max(1);
    let step_y = (h / 256).max(1);

    let mut left = 0usize;
    while left < max_trim_x && (col_p80(left) < dark_holder_thr || col_p80(left) > 0.97) {
        left += step_x;
    }
    let mut right = w - 1;
    while (w - 1 - right) < max_trim_x && (col_p80(right) < dark_holder_thr || col_p80(right) > 0.97) {
        right = right.saturating_sub(step_x);
    }
    let mut top = 0usize;
    while top < max_trim_y && (row_p80(top) < dark_holder_thr || row_p80(top) > 0.97) {
        top += step_y;
    }
    let mut bottom = h - 1;
    while (h - 1 - bottom) < max_trim_y && (row_p80(bottom) < dark_holder_thr || row_p80(bottom) > 0.97) {
        bottom = bottom.saturating_sub(step_y);
    }

    // Add a 4% inset past the detected holder edge to skip the film rebate / sprocket edge.
    let inset_x = ((right.saturating_sub(left)) as f32 * 0.04) as usize;
    let inset_y = ((bottom.saturating_sub(top)) as f32 * 0.04) as usize;
    mx = mx.max(left + inset_x).min(w / 3);
    my = my.max(top + inset_y).min(h / 3);
    let x1 = (w.saturating_sub(((w as f32) * margin) as usize))
        .min(right.saturating_sub(inset_x))
        .max(mx + 16)
        .min(w);
    let y1 = (h.saturating_sub(((h as f32) * margin) as usize))
        .min(bottom.saturating_sub(inset_y))
        .max(my + 16)
        .min(h);
    (mx, my, x1, y1)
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

    // Automatically detect the inner film area (excluding wide opaque camera-scan holders
    // such as a 6×6 negative centered on a 3:2 sensor) before estimating levels.
    let (x0, y0, x1, y1) = detect_metering_rect(rgb, w, h, opts.border_margin);
    let step_x = ((x1 - x0) / 256).max(1);
    let step_y = ((y1 - y0) / 256).max(1);

    let mut samples: [Vec<f32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    let upper_lim = opts
        .film_base
        .map(|b| [b[0] * 1.15, b[1] * 1.15, b[2] * 1.15])
        .unwrap_or([0.985; 3]);
    let lower_lim = opts
        .film_base
        .map(|b| [(b[0] * 0.004).max(0.001), (b[1] * 0.004).max(0.001), (b[2] * 0.004).max(0.001)])
        .unwrap_or([0.002; 3]);
    for y in (y0..y1).step_by(step_y) {
        for x in (x0..x1).step_by(step_x) {
            let p = rgb[y * w + x];
            if p[0] > lower_lim[0]
                && p[1] > lower_lim[1]
                && p[2] > lower_lim[2]
                && p[0] < upper_lim[0]
                && p[1] < upper_lim[1]
                && p[2] < upper_lim[2]
            {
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
        for y in (y0..y1).step_by(step_y) {
            for x in (x0..x1).step_by(step_x) {
                let p = rgb[y * w + x];
                if p[1] > 1e-4 {
                    for c in 0..3 {
                        samples[c].push(p[c].max(EPS));
                    }
                }
            }
        }
    }

    // Film base: user-picked rebate sample when supplied, else 99.5th percentile transmission.
    let base: [f32; 3] = match opts.film_base {
        Some(picked) => [picked[0].max(1e-3), picked[1].max(1e-3), picked[2].max(1e-3)],
        None => std::array::from_fn(|c| {
            if samples[c].is_empty() {
                return 1.0;
            }
            percentile(&mut samples[c], 99.5).max(1e-3)
        }),
    };

    // Compute density samples above base: d = log10(base / v).
    // When film_base is user-picked, clamp dmin >= 0.0 so the picked clear rebate defines pure black.
    let min_floor = if opts.film_base.is_some() { 0.0f32 } else { f32::NEG_INFINITY };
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
        let lo = percentile(&mut d_all, opts.black_pct).max(min_floor);
        let hi = percentile(&mut d_all, opts.white_pct).max(lo + 0.15);
        dens[0] = vec![lo, hi];
    } else {
        for c in 0..3 {
            let mut dc: Vec<f32> = samples[c]
                .iter()
                .map(|&v| (base[c] / v.max(EPS)).log10())
                .collect();
            let lo = percentile(&mut dc, opts.black_pct).max(min_floor);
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
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_unstable_by(f32::total_cmp);
    let idx = (((vals.len() - 1) as f32) * (pct / 100.0)).round() as usize;
    vals[idx.min(vals.len() - 1)]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn holder_borders_do_not_crush_centered_6x6_negative_and_picked_base_works() {
        let (w, h) = (180usize, 120usize);
        let mut rgb = vec![[0.008f32; 3]; w * h]; // matte black negative holder on left/right 20%
        for y in 6..114 {
            for x in 36..144 {
                // Inside 6x6 negative: transmission spans 0.06 (highlights) to 0.55 (film base)
                let t = (x - 36) as f32 / 108.0;
                let v = 0.06 + 0.49 * t;
                rgb[y * w + x] = [v, v, v];
            }
        }
        let (pos, rep) = invert_negative(&rgb, w, h, ConvertOptions::default());
        assert!(rep.is_bw);
        assert!(
            pos[60 * w + 38][0] > 0.70,
            "highlight crushed by holder border: got {:.3} (dmin={:?} dmax={:?})",
            pos[60 * w + 38][0],
            rep.dmin,
            rep.dmax
        );
        let picked = sample_film_base(&rgb, w, h, 140, 60, 2);
        let (_, rep2) = invert_negative(
            &rgb,
            w,
            h,
            ConvertOptions {
                film_base: Some(picked),
                ..Default::default()
            },
        );
        assert!((rep2.base[0] - picked[0]).abs() < 1e-4);
    }
}
