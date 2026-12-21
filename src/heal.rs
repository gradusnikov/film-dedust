//! Texture-preserving film dust & scratch healing in linear log-transmission space.
//!
//! Each connected defect region is healed in `log2(max(v, 1e-6))`:
//! - Tiny specks (≤ 24 px): fast harmonic (Laplace) membrane interpolation via SOR.
//! - Compact medium/large blobs (> 24 px): **Poisson seamless cloning** from the
//!   cleanest nearby matching donor patch (24 angles × 6 radii), copying authentic
//!   film grain & high-frequency texture (`donor − harmonic(donor)`) onto the
//!   target region's harmonic membrane (`harmonic(target)`).
//! - **Long thin scratches & hairs** (length ≥ 96 px, aspect ratio ≥ 6): split
//!   along their principal axis into 72 px oriented strips and healed with
//!   **perpendicular-constrained donor offsets** (`±(local_width + 4..36 px)`
//!   normal to the local scratch tangent), pulling tone-matched grain from
//!   immediately beside the scratch instead of sliding along it or jumping across
//!   nearby sky/cloud/horizon boundaries.
use rayon::prelude::*;

const EPS: f32 = 1e-6;
const TINY: usize = 24;
const PAD: usize = 5;
const PIECE: usize = 128;
const PIECE_MARGIN: usize = 16;
const SCRATCH_MIN_LEN: f32 = 96.0;
const SCRATCH_MIN_ASPECT: f32 = 6.0;
const SCRATCH_STRIP: f32 = 72.0;
const DISTANCES: [f32; 6] = [1.4, 2.0, 2.7, 3.5, 4.5, 6.0];
const ANGLES: usize = 24;

#[derive(Debug, Default, Clone, Copy)]
pub struct HealStats {
    pub regions: usize,
    pub donor_pieces: usize,
    pub diffused_pieces: usize,
    pub healed_pixels: usize,
}

struct Component {
    pixels: Vec<usize>,
    bounds: [usize; 4], // [x0, y0, x1, y1)
}

#[derive(Clone, Copy)]
struct NormalHint {
    nx: f32,
    ny: f32,
    width: f32,
}

struct HealPieceSpec {
    pixels: Vec<usize>,
    bounds: [usize; 4],
    pad: usize,
    normal_hint: Option<NormalHint>,
}

type PiecePatch = (Vec<(usize, [f32; 3])>, bool);

/// Computes PCA major-axis tangent `(tx, ty)`, normal `(nx, ny)`, and projected
/// `(min_t, max_t, min_n, max_n)` for a set of pixel indices.
fn principal_frame(pixels: &[usize], w: usize) -> (f32, f32, f32, f32, f32, f32, f32, f32, f32, f32) {
    let n = pixels.len().max(1) as f32;
    let (mut mx, mut my) = (0.0f32, 0.0f32);
    for &idx in pixels {
        mx += (idx % w) as f32;
        my += (idx / w) as f32;
    }
    mx /= n;
    my /= n;

    let (mut cxx, mut cxy, mut cyy) = (0.0f32, 0.0f32, 0.0f32);
    for &idx in pixels {
        let dx = (idx % w) as f32 - mx;
        let dy = (idx / w) as f32 - my;
        cxx += dx * dx;
        cxy += dx * dy;
        cyy += dy * dy;
    }
    let angle = 0.5 * (2.0 * cxy).atan2(cxx - cyy);
    let tx = angle.cos();
    let ty = angle.sin();
    let nx = -ty;
    let ny = tx;

    let (mut t_min, mut t_max) = (f32::INFINITY, f32::NEG_INFINITY);
    let (mut n_min, mut n_max) = (f32::INFINITY, f32::NEG_INFINITY);
    for &idx in pixels {
        let dx = (idx % w) as f32 - mx;
        let dy = (idx / w) as f32 - my;
        let pt = dx * tx + dy * ty;
        let pn = dx * nx + dy * ny;
        t_min = t_min.min(pt);
        t_max = t_max.max(pt);
        n_min = n_min.min(pn);
        n_max = n_max.max(pn);
    }
    (mx, my, tx, ty, nx, ny, t_min, t_max, n_min, n_max)
}

fn tight_bounds(pixels: &[usize], w: usize) -> [usize; 4] {
    let mut b = [usize::MAX, usize::MAX, 0, 0];
    for &idx in pixels {
        let (x, y) = (idx % w, idx / w);
        b[0] = b[0].min(x);
        b[1] = b[1].min(y);
        b[2] = b[2].max(x + 1);
        b[3] = b[3].max(y + 1);
    }
    b
}

/// Heals all `true` pixels in `mask` on an interleaved linear RGB `[H * W * 3]` buffer.
pub fn heal_rgb(rgb: &mut [[f32; 3]], mask: &[bool], w: usize, h: usize) -> HealStats {
    let comps = extract_components(mask, w, h);
    if comps.is_empty() {
        return HealStats::default();
    }

    // Build healing pieces:
    // - Long thin scratches/hairs -> 72 px oriented strips with perpendicular donor hint.
    // - Large compact blobs -> 128 x 128 grid chunks.
    // - Compact blobs <= 256 x 256 -> single piece.
    let mut pieces: Vec<HealPieceSpec> = Vec::new();
    for c in &comps {
        let [x0, y0, x1, y1] = c.bounds;
        let bw = x1 - x0;
        let bh = y1 - y0;

        let (mx, my, tx, ty, _nx, _ny, t_min, t_max, _n_min, _n_max) =
            principal_frame(&c.pixels, w);
        let length = (t_max - t_min).max(1.0);
        let eff_width = (c.pixels.len() as f32 / length).max(1.0);

        if length >= SCRATCH_MIN_LEN && length / eff_width >= SCRATCH_MIN_ASPECT {
            let n_strips = (length / SCRATCH_STRIP).ceil().max(1.0) as usize;
            let mut strips: Vec<Vec<usize>> = vec![Vec::new(); n_strips];
            for &idx in &c.pixels {
                let dx = (idx % w) as f32 - mx;
                let dy = (idx / w) as f32 - my;
                let proj = dx * tx + dy * ty;
                let s = (((proj - t_min) / SCRATCH_STRIP).floor().max(0.0) as usize)
                    .min(n_strips - 1);
                strips[s].push(idx);
            }
            for pxs in strips {
                if pxs.is_empty() {
                    continue;
                }
                let (_, _, _, _, lnx, lny, lt_min, lt_max, ln_min, ln_max) =
                    principal_frame(&pxs, w);
                let l_len = (lt_max - lt_min).max(1.0);
                let l_w = (ln_max - ln_min + 1.0)
                    .min((pxs.len() as f32 / l_len) * 2.2 + 2.0)
                    .clamp(2.0, 28.0);
                let b = tight_bounds(&pxs, w);
                pieces.push(HealPieceSpec {
                    pixels: pxs,
                    bounds: b,
                    pad: 6,
                    normal_hint: Some(NormalHint {
                        nx: lnx,
                        ny: lny,
                        width: l_w,
                    }),
                });
            }
        } else if bw * bh <= 256 * 256 {
            pieces.push(HealPieceSpec {
                pixels: c.pixels.clone(),
                bounds: c.bounds,
                pad: PAD,
                normal_hint: None,
            });
        } else {
            // Partition pixels into PIECE x PIECE grid cells.
            let gx0 = x0 / PIECE;
            let gy0 = y0 / PIECE;
            let gx1 = (x1 - 1) / PIECE;
            let gy1 = (y1 - 1) / PIECE;
            let cols = gx1 - gx0 + 1;
            let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); cols * (gy1 - gy0 + 1)];
            for &idx in &c.pixels {
                let gx = (idx % w) / PIECE - gx0;
                let gy = (idx / w) / PIECE - gy0;
                buckets[gy * cols + gx].push(idx);
            }
            for pxs in buckets {
                if pxs.is_empty() {
                    continue;
                }
                let b = tight_bounds(&pxs, w);
                pieces.push(HealPieceSpec {
                    pixels: pxs,
                    bounds: b,
                    pad: PIECE_MARGIN,
                    normal_hint: None,
                });
            }
        }
    }

    // Solve all pieces in parallel against the immutable input scan.
    let img_ref: &[[f32; 3]] = rgb;
    let results: Vec<PiecePatch> = pieces
        .par_iter()
        .map(|spec| {
            heal_piece(
                img_ref,
                mask,
                w,
                h,
                &spec.pixels,
                spec.bounds,
                spec.pad,
                spec.normal_hint,
            )
        })
        .collect();

    let mut stats = HealStats {
        regions: comps.len(),
        ..Default::default()
    };
    for (updates, used_donor) in results {
        if used_donor {
            stats.donor_pieces += 1;
        } else {
            stats.diffused_pieces += 1;
        }
        stats.healed_pixels += updates.len();
        for (idx, val) in updates {
            rgb[idx] = val;
        }
    }
    stats
}

fn extract_components(mask: &[bool], w: usize, h: usize) -> Vec<Component> {
    let n = w * h;
    let mut seen = vec![false; n];
    let mut stack = Vec::new();
    let mut comps = Vec::new();

    for start in 0..n {
        if !mask[start] || seen[start] {
            continue;
        }
        seen[start] = true;
        stack.push(start);
        let mut pixels = Vec::new();
        let mut bounds = [usize::MAX, usize::MAX, 0, 0];
        while let Some(i) = stack.pop() {
            pixels.push(i);
            let x = i % w;
            let y = i / w;
            bounds[0] = bounds[0].min(x);
            bounds[1] = bounds[1].min(y);
            bounds[2] = bounds[2].max(x + 1);
            bounds[3] = bounds[3].max(y + 1);
            let y0 = y.saturating_sub(1);
            let y1 = (y + 1).min(h - 1);
            let x0 = x.saturating_sub(1);
            let x1 = (x + 1).min(w - 1);
            for ny in y0..=y1 {
                let row = ny * w;
                for nx in x0..=x1 {
                    let nb = row + nx;
                    if mask[nb] && !seen[nb] {
                        seen[nb] = true;
                        stack.push(nb);
                    }
                }
            }
        }
        comps.push(Component { pixels, bounds });
    }
    comps
}

#[allow(clippy::too_many_arguments)]
fn heal_piece(
    rgb: &[[f32; 3]],
    global_mask: &[bool],
    w: usize,
    h: usize,
    pixels: &[usize],
    bounds: [usize; 4],
    pad: usize,
    normal_hint: Option<NormalHint>,
) -> (Vec<(usize, [f32; 3])>, bool) {
    let [bx0, by0, bx1, by1] = bounds;
    let x0 = bx0.saturating_sub(pad);
    let y0 = by0.saturating_sub(pad);
    let x1 = (bx1 + pad).min(w);
    let y1 = (by1 + pad).min(h);
    let pw = x1 - x0;
    let ph = y1 - y0;

    // Local mask: all globally masked pixels inside the window (so neighboring dust never leaks in).
    let mut local_mask = vec![false; pw * ph];
    let mut clean_count = 0usize;
    let mut target_log = vec![[0.0f32; 3]; pw * ph];
    for ly in 0..ph {
        for lx in 0..pw {
            let gi = (y0 + ly) * w + (x0 + lx);
            let li = ly * pw + lx;
            if global_mask[gi] {
                local_mask[li] = true;
            } else {
                clean_count += 1;
            }
            let p = rgb[gi];
            target_log[li] = [
                p[0].max(EPS).log2(),
                p[1].max(EPS).log2(),
                p[2].max(EPS).log2(),
            ];
        }
    }
    if clean_count == 0 {
        return (Vec::new(), false);
    }

    // Compute mean clean-border value for fast SOR initialization.
    let mut mean = [0.0f32; 3];
    for (i, &m) in local_mask.iter().enumerate() {
        if !m {
            for c in 0..3 {
                mean[c] += target_log[i][c];
            }
        }
    }
    for m in &mut mean {
        *m /= clean_count as f32;
    }

    // Solve harmonic membrane `H(target)` inside `local_mask`.
    let membrane = solve_harmonic(&target_log, &local_mask, pw, ph, mean);

    // Search for a clean nearby donor patch if region is big enough to show grain.
    let donor_offset = if pixels.len() > TINY {
        find_donor(
            rgb,
            global_mask,
            w,
            h,
            x0,
            y0,
            pw,
            ph,
            &local_mask,
            &target_log,
            normal_hint,
        )
    } else {
        None
    };

    let (final_log, used_donor) = if let Some((dx, dy)) = donor_offset {
        let mut donor_log = vec![[0.0f32; 3]; pw * ph];
        let mut d_mean = [0.0f32; 3];
        let mut d_cnt = 0usize;
        for ly in 0..ph {
            for lx in 0..pw {
                let gx = (x0 as isize + lx as isize + dx) as usize;
                let gy = (y0 as isize + ly as isize + dy) as usize;
                let li = ly * pw + lx;
                let p = rgb[gy * w + gx];
                let lp = [
                    p[0].max(EPS).log2(),
                    p[1].max(EPS).log2(),
                    p[2].max(EPS).log2(),
                ];
                donor_log[li] = lp;
                if !local_mask[li] {
                    for c in 0..3 {
                        d_mean[c] += lp[c];
                    }
                    d_cnt += 1;
                }
            }
        }
        if d_cnt > 0 {
            for m in &mut d_mean {
                *m /= d_cnt as f32;
            }
        }
        // Poisson seamless cloning: out = H(target) + (donor - H(donor))!
        // Preserves target's exact boundary tone while cloning donor's authentic film grain.
        let donor_membrane = solve_harmonic(&donor_log, &local_mask, pw, ph, d_mean);
        let mut out = membrane;
        for i in 0..pw * ph {
            if local_mask[i] {
                for c in 0..3 {
                    let texture = (donor_log[i][c] - donor_membrane[i][c]).clamp(-1.5, 1.5);
                    out[i][c] += texture;
                }
            }
        }
        (out, true)
    } else {
        (membrane, false)
    };

    let mut updates = Vec::with_capacity(pixels.len());
    for &gi in pixels {
        let lx = (gi % w) - x0;
        let ly = (gi / w) - y0;
        let lp = final_log[ly * pw + lx];
        updates.push((
            gi,
            [
                lp[0].exp2().clamp(0.0, 1.0),
                lp[1].exp2().clamp(0.0, 1.0),
                lp[2].exp2().clamp(0.0, 1.0),
            ],
        ));
    }
    (updates, used_donor)
}

/// Solves Δu = 0 on `mask` with Dirichlet boundary conditions outside `mask` via SOR.
fn solve_harmonic(
    vals: &[[f32; 3]],
    mask: &[bool],
    pw: usize,
    ph: usize,
    init: [f32; 3],
) -> Vec<[f32; 3]> {
    let mut u = vals.to_vec();
    let mut active = Vec::new();
    for (i, &m) in mask.iter().enumerate() {
        if m {
            u[i] = init;
            active.push(i);
        }
    }
    if active.is_empty() {
        return u;
    }

    // Optimal SOR relaxation factor for grid diameter
    let span = pw.max(ph).max(4) as f32;
    let omega = (2.0 / (1.0 + std::f32::consts::PI / span)).clamp(1.2, 1.88);
    let max_iters = ((span * 2.5) as usize).clamp(40, 260);

    for _ in 0..max_iters {
        let mut max_delta = 0.0f32;
        for &i in &active {
            let x = i % pw;
            let y = i / pw;
            let mut sum = [0.0f32; 3];
            let mut cnt = 0.0f32;
            if x > 0 {
                let nb = u[i - 1];
                for c in 0..3 { sum[c] += nb[c]; }
                cnt += 1.0;
            }
            if x + 1 < pw {
                let nb = u[i + 1];
                for c in 0..3 { sum[c] += nb[c]; }
                cnt += 1.0;
            }
            if y > 0 {
                let nb = u[i - pw];
                for c in 0..3 { sum[c] += nb[c]; }
                cnt += 1.0;
            }
            if y + 1 < ph {
                let nb = u[i + pw];
                for c in 0..3 { sum[c] += nb[c]; }
                cnt += 1.0;
            }
            if cnt > 0.0 {
                let inv = 1.0 / cnt;
                for c in 0..3 {
                    let target = sum[c] * inv;
                    let delta = (target - u[i][c]) * omega;
                    u[i][c] += delta;
                    max_delta = max_delta.max(delta.abs());
                }
            }
        }
        if max_delta < 1e-4 {
            break;
        }
    }
    u
}

/// Finds the cleanest nearby donor patch `(dx, dy)` whose border matches the target ring.
/// When `normal_hint` is present (long scratch/hair strip), prioritizes tight perpendicular
/// offsets on both sides of the scratch so donors stay tone- and grain-matched right beside
/// the defect instead of jumping across distant sky/cloud/horizon boundaries.
#[allow(clippy::too_many_arguments)]
fn find_donor(
    rgb: &[[f32; 3]],
    global_mask: &[bool],
    w: usize,
    h: usize,
    x0: usize,
    y0: usize,
    pw: usize,
    ph: usize,
    local_mask: &[bool],
    target_log: &[[f32; 3]],
    normal_hint: Option<NormalHint>,
) -> Option<(isize, isize)> {
    // Collect clean border ring pixels around `local_mask` (up to ~160 samples for speed).
    let mut ring = Vec::new();
    for ly in 0..ph {
        for lx in 0..pw {
            let li = ly * pw + lx;
            if local_mask[li] {
                continue;
            }
            let near_mask = (lx > 0 && local_mask[li - 1])
                || (lx + 1 < pw && local_mask[li + 1])
                || (ly > 0 && local_mask[li - pw])
                || (ly + 1 < ph && local_mask[li + pw]);
            if near_mask {
                ring.push((lx, ly, target_log[li]));
            }
        }
    }
    if ring.is_empty() {
        return None;
    }
    let step = (ring.len() / 160).max(1);
    let sampled_ring: Vec<(usize, usize, [f32; 3])> = ring.into_iter().step_by(step).collect();

    // Sample points inside `local_mask` to verify donor is 100% dust-free.
    let masked_pts: Vec<(usize, usize)> = (0..pw * ph)
        .filter(|&i| local_mask[i])
        .map(|i| (i % pw, i / pw))
        .collect();

    let eval_candidate = |dx: isize, dy: isize, dist_penalty: f32| -> Option<f32> {
        let nx0 = x0 as isize + dx;
        let ny0 = y0 as isize + dy;
        if nx0 < 0 || ny0 < 0 || (nx0 as usize + pw) > w || (ny0 as usize + ph) > h {
            return None;
        }
        let clean = masked_pts.iter().all(|&(lx, ly)| {
            let gi = (ny0 as usize + ly) * w + (nx0 as usize + lx);
            !global_mask[gi]
        });
        if !clean {
            return None;
        }
        let mut err = 0.0f32;
        for &(lx, ly, tlog) in &sampled_ring {
            let gi = (ny0 as usize + ly) * w + (nx0 as usize + lx);
            let p = rgb[gi];
            for c in 0..3 {
                let d = p[c].max(EPS).log2() - tlog[c];
                err += d * d;
            }
        }
        Some(err / (sampled_ring.len() as f32) + dist_penalty)
    };

    let mut best: Option<(f32, isize, isize)> = None;

    // 1. Perpendicular-strip search for long scratches/hairs.
    if let Some(hint) = normal_hint {
        let tx = hint.ny;
        let ty = -hint.nx;
        let perp_gaps: [f32; 9] = [3.0, 5.0, 8.0, 11.0, 15.0, 20.0, 26.0, 34.0, 44.0];
        let tan_shifts: [f32; 5] = [0.0, -6.0, 6.0, -14.0, 14.0];
        for (gi, &gap) in perp_gaps.iter().enumerate() {
            let d_perp = hint.width + gap;
            for &side in &[-1.0f32, 1.0f32] {
                for &t_shift in &tan_shifts {
                    let dx = (side * d_perp * hint.nx + t_shift * tx).round() as isize;
                    let dy = (side * d_perp * hint.ny + t_shift * ty).round() as isize;
                    if let Some(score) = eval_candidate(dx, dy, 0.0015 * gi as f32)
                        && best.is_none_or(|b| score < b.0)
                    {
                        best = Some((score, dx, dy));
                    }
                }
            }
            if let Some((score, _, _)) = best
                && score < 0.025
            {
                return best.map(|(_, dx, dy)| (dx, dy));
            }
        }
        if best.is_some() {
            return best.map(|(_, dx, dy)| (dx, dy));
        }
    }

    // 2. Standard isotropic radial search (compact blobs & fallback).
    let base_r = (pw.max(ph) as f32 * 0.5).max(8.0);
    for &mult in &DISTANCES {
        let r = base_r * mult;
        for a in 0..ANGLES {
            let theta = (a as f32) * std::f32::consts::TAU / (ANGLES as f32);
            let dx = (r * theta.cos()).round() as isize;
            let dy = (r * theta.sin()).round() as isize;
            if let Some(score) = eval_candidate(dx, dy, 0.002 * mult)
                && best.is_none_or(|b| score < b.0)
            {
                best = Some((score, dx, dy));
            }
        }
        if let Some((score, _, _)) = best
            && score < 0.02
        {
            break;
        }
    }

    best.map(|(_, dx, dy)| (dx, dy))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn perpendicular_strip_healer_removes_long_scratch_on_gradient() {
        let (w, h) = (360usize, 120usize);
        let mut clean = vec![[0.0f32; 3]; w * h];
        for y in 0..h {
            // Smooth vertical sky gradient with subtle deterministic grain
            let base = 0.08 + 0.12 * (y as f32 / h as f32);
            for x in 0..w {
                let g = (((x * 37 + y * 91) % 19) as f32 / 19.0 - 0.5) * 0.008;
                let v = (base + g).clamp(0.01, 0.99);
                clean[y * w + x] = [v, v, v];
            }
        }
        let mut img = clean.clone();
        let mut mask = vec![false; w * h];
        // Inject a 300 x 8 px horizontal dark scratch across the middle
        for y in 56..64 {
            for x in 30..330 {
                img[y * w + x] = [0.02, 0.02, 0.02];
                mask[y * w + x] = true;
            }
        }
        let stats = heal_rgb(&mut img, &mask, w, h);
        assert_eq!(stats.regions, 1);
        assert!(stats.donor_pieces >= 4, "expected oriented strips, got {:?}", stats);
        let err: f32 = mask
            .iter()
            .enumerate()
            .filter(|&(_, &m)| m)
            .map(|(i, _)| (img[i][0] - clean[i][0]).abs())
            .sum::<f32>()
            / stats.healed_pixels as f32;
        assert!(err < 0.01, "expected tight residual error after perpendicular healing, got {err}");
    }
}
