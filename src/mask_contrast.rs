//! Mask-aware local grain contrast filter.
//!
//! Excludes high-confidence dust pixels (`conf >= 0.50`, dilated by 2 px) via
//! multi-source BFS before computing the 15 × 15 median background and σ = 8
//! local grain deviation, preventing large dust blobs (> 15 px) and dense dust
//! clouds from self-contaminating their own contrast score.
use rayon::prelude::*;
use std::collections::VecDeque;

const BACKGROUND: usize = 15;
const GRAIN_SMOOTH: f64 = 3.0;
const GRAIN_WINDOW: f64 = 8.0;
const TRUNCATE: f64 = 4.0;
const EPSILON: f64 = 1e-9;
const BLOCK: usize = 128;
const MASK_EXCLUDE_THRESHOLD: f32 = 0.50;
const MASK_EXCLUDE_DILATION: usize = 2;

/// Maps a 0..=100 Sensitivity slider to `(confidence_threshold, min_contrast)`,
/// matching RAWmakase's exact operating curve (50 → `(0.50, 4.0)`).
pub fn operating_point(sensitivity: f32) -> (f32, f64) {
    let s = sensitivity.clamp(0.0, 100.0);
    if s <= 50.0 {
        let t = s / 50.0;
        (0.70 + (0.50 - 0.70) * t, 7.0 + (4.0 - 7.0) * f64::from(t))
    } else {
        let t = (s - 50.0) / 50.0;
        (0.50 + (0.30 - 0.50) * t, 4.0 + (1.5 - 4.0) * f64::from(t))
    }
}

pub struct FilteredMask {
    pub mask: Vec<bool>,
    pub found_components: usize,
    pub kept_components: usize,
}

/// Applies threshold + optional mask-aware contrast filtering to produce an
/// 8-connected binary dust mask.
pub fn filter_detections(
    confidence: &[f32],
    intensity: &[f32],
    w: usize,
    h: usize,
    threshold: f32,
    min_contrast: Option<f64>,
) -> FilteredMask {
    let n = w * h;
    let over: Vec<usize> = confidence
        .iter()
        .enumerate()
        .filter_map(|(i, &c)| (c >= threshold).then_some(i))
        .collect();

    if over.is_empty() {
        return FilteredMask {
            mask: vec![false; n],
            found_components: 0,
            kept_components: 0,
        };
    }

    let contrasts: Option<Vec<f64>> = min_contrast.map(|_| {
        let filled = fill_dust_for_background(confidence, intensity, w, h);
        let bg_src = filled.as_deref().unwrap_or(intensity);
        sparse_contrast(bg_src, intensity, w, h, &over)
    });

    // Map pixel index -> position in `over` for fast 8-connected BFS.
    let mut pos_of = vec![u32::MAX; n];
    for (k, &idx) in over.iter().enumerate() {
        pos_of[idx] = k as u32;
    }

    let mut seen = vec![false; over.len()];
    let mut stack = Vec::new();
    let mut comp = Vec::new();
    let mut mask = vec![false; n];
    let mut found_components = 0usize;
    let mut kept_components = 0usize;

    for start in 0..over.len() {
        if seen[start] {
            continue;
        }
        seen[start] = true;
        stack.push(start);
        comp.clear();
        let mut max_c = f64::NEG_INFINITY;

        while let Some(k) = stack.pop() {
            let idx = over[k];
            comp.push(idx);
            if let Some(ref cs) = contrasts {
                max_c = max_c.max(cs[k]);
            }
            let x = idx % w;
            let y = idx / w;
            let y0 = y.saturating_sub(1);
            let y1 = (y + 1).min(h - 1);
            let x0 = x.saturating_sub(1);
            let x1 = (x + 1).min(w - 1);
            for ny in y0..=y1 {
                let row = ny * w;
                for nx in x0..=x1 {
                    let nk = pos_of[row + nx];
                    if nk != u32::MAX && !seen[nk as usize] {
                        seen[nk as usize] = true;
                        stack.push(nk as usize);
                    }
                }
            }
        }

        found_components += 1;
        let keep = match min_contrast {
            Some(mc) => max_c >= mc,
            None => true,
        };
        if keep {
            kept_components += 1;
            for &idx in &comp {
                mask[idx] = true;
            }
        }
    }

    FilteredMask {
        mask,
        found_components,
        kept_components,
    }
}

/// Dilates a binary mask `steps` times with an 8-connected 3 × 3 kernel.
pub fn dilate_mask(mask: &[bool], w: usize, h: usize, steps: usize) -> Vec<bool> {
    let mut cur = mask.to_vec();
    for _ in 0..steps {
        let mut next = cur.clone();
        for y in 0..h {
            let y0 = y.saturating_sub(1);
            let y1 = (y + 1).min(h - 1);
            for x in 0..w {
                if !cur[y * w + x] {
                    continue;
                }
                let x0 = x.saturating_sub(1);
                let x1 = (x + 1).min(w - 1);
                for ny in y0..=y1 {
                    let row = ny * w;
                    for nx in x0..=x1 {
                        next[row + nx] = true;
                    }
                }
            }
        }
        cur = next;
    }
    cur
}

fn fill_dust_for_background(confidence: &[f32], intensity: &[f32], w: usize, h: usize) -> Option<Vec<f32>> {
    let n = w * h;
    let mut excl = vec![false; n];
    let mut any = false;
    for (i, &c) in confidence.iter().enumerate() {
        if c >= MASK_EXCLUDE_THRESHOLD {
            excl[i] = true;
            any = true;
        }
    }
    if !any {
        return None;
    }
    excl = dilate_mask(&excl, w, h, MASK_EXCLUDE_DILATION);
    if excl.iter().all(|&e| e) {
        return None;
    }

    let mut filled = intensity.to_vec();
    let mut queue = VecDeque::new();
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let i = row + x;
            if excl[i] {
                continue;
            }
            let touches = (x > 0 && excl[i - 1])
                || (x + 1 < w && excl[i + 1])
                || (y > 0 && excl[i - w])
                || (y + 1 < h && excl[i + w]);
            if touches {
                queue.push_back(i);
            }
        }
    }
    while let Some(i) = queue.pop_front() {
        let val = filled[i];
        let x = i % w;
        let y = i / w;
        let nbs = [
            (x > 0).then(|| i - 1),
            (x + 1 < w).then(|| i + 1),
            (y > 0).then(|| i - w),
            (y + 1 < h).then(|| i + w),
        ];
        for nb in nbs.into_iter().flatten() {
            if excl[nb] {
                excl[nb] = false;
                filled[nb] = val;
                queue.push_back(nb);
            }
        }
    }
    Some(filled)
}

fn reflect(i: isize, n: usize) -> usize {
    if n <= 1 {
        return 0;
    }
    let period = 2 * n as isize;
    let m = i.rem_euclid(period);
    if m >= n as isize {
        (period - 1 - m) as usize
    } else {
        m as usize
    }
}

fn gaussian_kernel(sigma: f64) -> Vec<f64> {
    let radius = (TRUNCATE * sigma + 0.5) as isize;
    let a = -0.5 / (sigma * sigma);
    let full: Vec<f64> = (-radius..=radius)
        .map(|x| (a * (x * x) as f64).exp())
        .collect();
    let sum: f64 = full.iter().sum();
    full[radius as usize..].iter().map(|v| v / sum).collect()
}

fn reach(range: std::ops::Range<usize>, radius: usize, n: usize) -> std::ops::Range<usize> {
    let (mut lo, mut hi) = (usize::MAX, 0);
    let r = radius as isize;
    for i in [range.start, range.end - 1] {
        for j in -r..=r {
            let k = reflect(i as isize + j, n);
            lo = lo.min(k);
            hi = hi.max(k);
        }
    }
    lo.min(range.start)..hi.max(range.end - 1) + 1
}

fn gaussian_patch(
    source: &dyn Fn(usize, usize) -> f64,
    w: usize,
    h: usize,
    rows: std::ops::Range<usize>,
    cols: std::ops::Range<usize>,
    kernel: &[f64],
) -> Vec<f64> {
    let radius = kernel.len() - 1;
    let need = reach(cols.clone(), radius, w);
    let mut down = Vec::with_capacity(rows.len() * need.len());
    for y in rows.clone() {
        for x in need.clone() {
            let mut acc = source(y, x) * kernel[0];
            for k in (1..=radius).rev() {
                acc += (source(reflect(y as isize - k as isize, h), x)
                    + source(reflect(y as isize + k as isize, h), x))
                    * kernel[k];
            }
            down.push(acc);
        }
    }
    let row_len = need.len();
    let mut out = Vec::with_capacity(rows.len() * cols.len());
    for r in 0..rows.len() {
        let line = &down[r * row_len..(r + 1) * row_len];
        for x in cols.clone() {
            let mut acc = line[x - need.start] * kernel[0];
            for k in (1..=radius).rev() {
                let l = line[reflect(x as isize - k as isize, w) - need.start];
                let rt = line[reflect(x as isize + k as isize, w) - need.start];
                acc += (l + rt) * kernel[k];
            }
            out.push(acc);
        }
    }
    out
}

fn sparse_contrast(bg_src: &[f32], sample_src: &[f32], w: usize, h: usize, at: &[usize]) -> Vec<f64> {
    let k3 = gaussian_kernel(GRAIN_SMOOTH);
    let k8 = gaussian_kernel(GRAIN_WINDOW);
    let blocks_x = w.div_ceil(BLOCK);
    let mut by_block: Vec<Vec<usize>> = vec![Vec::new(); blocks_x * h.div_ceil(BLOCK)];
    for (k, &i) in at.iter().enumerate() {
        by_block[(i / w / BLOCK) * blocks_x + (i % w / BLOCK)].push(k);
    }

    let chunks: Vec<Vec<(usize, f64)>> = by_block
        .par_iter()
        .filter(|ks| !ks.is_empty())
        .map(|ks| {
            let (mut r0, mut r1, mut c0, mut c1) = (h, 0, w, 0);
            for &k in ks {
                let (y, x) = (at[k] / w, at[k] % w);
                r0 = r0.min(y);
                r1 = r1.max(y + 1);
                c0 = c0.min(x);
                c1 = c1.max(x + 1);
            }
            let rows = r0..r1;
            let cols = c0..c1;
            let win_r = k8.len() - 1;
            let res_rows = reach(rows.clone(), win_r, h);
            let res_cols = reach(cols.clone(), win_r, w);
            let src_fn = |y: usize, x: usize| f64::from(bg_src[y * w + x]);
            let mut sq = gaussian_patch(&src_fn, w, h, res_rows.clone(), res_cols.clone(), &k3);
            let rc_len = res_cols.len();
            for (ri, y) in res_rows.clone().enumerate() {
                for (ci, x) in res_cols.clone().enumerate() {
                    let idx = ri * rc_len + ci;
                    let d = f64::from(bg_src[y * w + x]) - sq[idx];
                    sq[idx] = d * d;
                }
            }
            let sq_fn = |y: usize, x: usize| sq[(y - res_rows.start) * rc_len + (x - res_cols.start)];
            let grain = gaussian_patch(&sq_fn, w, h, rows.clone(), cols.clone(), &k8);
            let c_len = cols.len();

            let mut win = Vec::with_capacity(BACKGROUND * BACKGROUND);
            let half = (BACKGROUND / 2) as isize;
            let mut out = Vec::with_capacity(ks.len());
            for &k in ks {
                let (y, x) = (at[k] / w, at[k] % w);
                win.clear();
                for dy in -half..=half {
                    let yy = reflect(y as isize + dy, h);
                    for dx in -half..=half {
                        win.push(f64::from(bg_src[yy * w + reflect(x as isize + dx, w)]));
                    }
                }
                let mid = win.len() / 2;
                let bg = *win.select_nth_unstable_by(mid, f64::total_cmp).1;
                let g = grain[(y - rows.start) * c_len + (x - cols.start)].max(0.0).sqrt() + EPSILON;
                out.push((k, (bg - f64::from(sample_src[y * w + x])) / g));
            }
            out
        })
        .collect();

    let mut out = vec![0.0; at.len()];
    for chunk in chunks {
        for (k, v) in chunk {
            out[k] = v;
        }
    }
    out
}
