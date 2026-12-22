use super::Component;
use half::f16;
use rayon::prelude::*;

pub(super) fn reflect(x: isize, n: usize) -> usize {
    if n == 1 {
        return 0;
    }
    let period = 2 * (n - 1);
    let i = x.unsigned_abs() % period;
    i.min(period - i)
}

fn fp16(v: f32) -> f32 {
    f16::from_f32(v).to_f32()
}

// Match INTER_AREA for non-integral reduction ratios. The encoder was trained
// with half-precision density samples, then stretched between percentiles 2 and 98.
fn reduce_axis(n: usize, out: usize) -> Vec<Vec<(usize, f32)>> {
    (0..out)
        .map(|i| {
            let lo = i * n;
            let hi = lo + n;
            (lo / out..hi.div_ceil(out))
                .map(|j| {
                    let overlap = hi.min((j + 1) * out) - lo.max(j * out);
                    (j, overlap as f32 / n as f32)
                })
                .collect()
        })
        .collect()
}
fn linear(i: usize, n: usize, out: usize) -> (usize, usize, f32) {
    let x = ((i as f32 + 0.5) * (n as f32 / out as f32) - 0.5).clamp(0., (n - 1) as f32);
    (x as usize, (x as usize + 1).min(n - 1), x.fract())
}
pub(super) fn positive(tone: &[f32], w: usize, h: usize) -> (Vec<f32>, usize, usize) {
    // Limit attention memory on very large scans, retaining the training scale up to 6000x4000.
    let scale = 8f64
        .max(((w * h) as f64 / 400000.).sqrt())
        .max(w.max(h) as f64 / 1120.);
    let down = |n: usize| ((n as f64 / scale).round_ties_even() as usize).max(1);
    let (a, b) = (down(w), down(h));
    let xs = reduce_axis(w, a);
    let ys = reduce_axis(h, b);
    let mut small = vec![0f32; a * b];
    small.par_chunks_mut(a).enumerate().for_each(|(j, row)| {
        for &(y, wy) in &ys[j] {
            let src = &tone[y * w..(y + 1) * w];
            for (p, cols) in row.iter_mut().zip(&xs) {
                *p += wy * cols.iter().map(|&(x, wx)| wx * src[x]).sum::<f32>();
            }
        }
        row.iter_mut().for_each(|p| *p = fp16(*p));
    });
    let mut sorted = small.clone();
    sorted.sort_unstable_by(f32::total_cmp);
    let quantile = |q: f64| {
        let u = q * (sorted.len() - 1) as f64;
        let i = u as usize;
        sorted[i] + u.fract() as f32 * (sorted[(i + 1).min(sorted.len() - 1)] - sorted[i])
    };
    let lo = quantile(0.02);
    let span = (quantile(0.98) - lo).max(0.01);
    for p in &mut small {
        *p = ((*p - lo) / span).clamp(0., 1.);
    }
    let align = |n: usize| 14 * ((n as f64 / 14.).round_ties_even() as usize).max(7);
    let (iw, ih) = (align(a), align(b));
    let mut image = vec![0.; iw * ih];
    for (j, row) in image.chunks_mut(iw).enumerate() {
        let (y0, y1, fy) = linear(j, b, ih);
        for (i, p) in row.iter_mut().enumerate() {
            let (x0, x1, fx) = linear(i, a, iw);
            let line = |y| small[y * a + x0] * (1. - fx) + small[y * a + x1] * fx;
            *p = line(y0) * (1. - fy) + line(y1) * fy;
        }
    }
    (image, iw, ih)
}

pub(super) fn blur(src: &[f32], w: usize, h: usize, sigma: f32) -> Vec<f32> {
    let mut kernel = [0f32; 7];
    for (j, k) in kernel.iter_mut().enumerate() {
        *k = (-0.5 * ((j as f32 - 3.) / sigma).powi(2)).exp();
    }
    let sum = kernel.iter().sum::<f32>();
    for k in &mut kernel {
        *k /= sum;
    }
    let mut tmp = vec![0.; w * h];
    let mut out = vec![0.; w * h];
    let first = |y: usize, row: &mut [f32]| {
        let line = &src[y * w..(y + 1) * w];
        for (x, p) in row.iter_mut().enumerate() {
            for (i, k) in kernel.iter().enumerate() {
                let j = if x >= 3 && x + 3 < w {
                    x + i - 3
                } else {
                    reflect((x + i) as isize - 3, w)
                };
                *p += k * line[j];
            }
        }
    };
    if w * h > 65536 {
        tmp.par_chunks_mut(w)
            .enumerate()
            .for_each(|(y, row)| first(y, row));
    } else {
        for (y, row) in tmp.chunks_mut(w).enumerate() {
            first(y, row);
        }
    }
    let second = |y: usize, row: &mut [f32]| {
        for (i, k) in kernel.iter().enumerate() {
            let start = reflect((y + i) as isize - 3, h) * w;
            for (p, q) in row.iter_mut().zip(&tmp[start..start + w]) {
                *p += k * q;
            }
        }
    };
    if w * h > 65536 {
        out.par_chunks_mut(w)
            .enumerate()
            .for_each(|(y, row)| second(y, row));
    } else {
        for (y, row) in out.chunks_mut(w).enumerate() {
            second(y, row);
        }
    }
    out
}
fn stats(v: &[f32]) -> (f32, f32) {
    let mean = (v.iter().map(|&x| x as f64).sum::<f64>() / v.len() as f64) as f32;
    let var = v.iter().map(|x| ((x - mean) as f64).powi(2)).sum::<f64>() / v.len() as f64;
    (mean, var.sqrt() as f32)
}

fn normalize(dst: &mut [f32], v: &[f32], (mean, sd): (f32, f32)) {
    for (p, x) in dst.iter_mut().zip(v) {
        *p = fp16(((x - mean) / (sd + 0.018)).clamp(-5., 5.));
    }
}
pub(super) fn local(
    tone: &[f32],
    mask: &[bool],
    w: usize,
    h: usize,
    c: &Component,
    patch: &mut [f32],
    f: &mut [f32],
) {
    const L: usize = 48;
    const W: usize = 192;
    const N: usize = L * L;
    let (cx, cy) = ((c.left + c.w / 2) as isize, (c.top + c.h / 2) as isize);
    let mut wide = vec![0.; W * W];
    let mut small = vec![0.; N];
    let mut context = vec![0.; N];
    let mut core = Vec::new();
    for y in 0..W {
        let sy = cy + y as isize - 96;
        let row = reflect(sy, h) * w;
        for x in 0..W {
            let sx = cx + x as isize - 96;
            let col = reflect(sx, w);
            let v = tone[row + col];
            wide[y * W + x] = v;
            let i = (y / 4) * L + x / 4;
            context[i] += v / 16.;
            if (sx as usize) < w && (sy as usize) < h && mask[row + col] {
                patch[3 * N + i] += 1. / 16.;
            }
            if (72..120).contains(&x) && (72..120).contains(&y) {
                small[(y - 72) * L + x - 72] = v;
            }
        }
    }
    for &p in &c.pixels {
        let x = (p % w) as isize - cx;
        let y = (p / w) as isize - cy;
        patch[3 * N + (y + 96) as usize / 4 * L + (x + 96) as usize / 4] -= 1. / 16.;
        if (-24..24).contains(&x) && (-24..24).contains(&y) {
            patch[N + (y + 24) as usize * L + (x + 24) as usize] = 1.;
            core.push(tone[p]);
        }
    }
    if core.is_empty() {
        for y in 22..26 {
            core.extend_from_slice(&small[y * L + 22..y * L + 26]);
        }
    }
    let mut hp = blur(&small, L, L, 1.25);
    for (p, v) in hp.iter_mut().zip(&small) {
        *p = v - *p;
    }
    let sm_stats = stats(&small);
    let wide_stats = stats(&wide);
    let hp_stats = stats(&hp);
    normalize(&mut patch[..N], &small, sm_stats);
    normalize(&mut patch[2 * N..3 * N], &context, stats(&context));
    normalize(&mut patch[4 * N..], &hp, hp_stats);
    let area = c.pixels.len() as f32;
    let longest = c.w.max(c.h) as f32;
    f[..5].copy_from_slice(&[
        area.ln_1p(),
        (longest / c.w.min(c.h) as f32).ln(),
        area / (c.w * c.h) as f32,
        longest.ln(),
        patch[3 * N..4 * N].iter().sum::<f32>().sqrt(),
    ]);
    let max = core.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let avg = stats(&core).0;
    for (j, (v, (mean, sd))) in [(&small, sm_stats), (&wide, wide_stats)]
        .into_iter()
        .enumerate()
    {
        f[5 + 2 * j] = (sd + 0.002).ln();
        f[6 + 2 * j] = (max - mean) / (sd + 0.02);
        f[11 + 2 * j] = v.iter().filter(|&&x| x > max - 0.03).count() as f32 / v.len() as f32;
        f[12 + 2 * j] = (max - avg) / (sd + 0.015);
    }
    f[9] = (hp_stats.1 + 0.002).ln();
    f[10] = hp.iter().copied().fold(f32::NEG_INFINITY, f32::max) / (hp_stats.1 + 0.01);
}
