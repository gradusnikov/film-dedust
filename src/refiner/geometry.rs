//! Directional edge profiles and nearby component geometry, in source pixels.
use super::{Component, features::reflect};
use std::collections::HashMap;
use std::sync::LazyLock;
const N: usize = 36;
static ANGLES: LazyLock<[(f32, f32); N]> = LazyLock::new(|| {
    std::array::from_fn(|i| {
        let a = i as f32 * (std::f64::consts::PI / N as f64) as f32;
        (a.cos(), a.sin())
    })
});

pub(super) struct Index<'a> {
    parts: &'a [Component],
    grid: HashMap<(i32, i32), Vec<usize>>,
}
#[derive(Clone, Copy)]
struct Neighbor {
    id: usize,
    x: f32,
    y: f32,
    dist: f32,
}
impl Index<'_> {
    pub(super) fn new(parts: &[Component]) -> Index<'_> {
        let mut grid: HashMap<_, Vec<_>> = HashMap::new();
        for (i, c) in parts.iter().enumerate() {
            let (x, y) = c.center();
            grid.entry((x as i32 / 128, y as i32 / 128))
                .or_default()
                .push(i);
        }
        Index { parts, grid }
    }
    fn near(&self, i: usize) -> Vec<Neighbor> {
        let (x, y) = self.parts[i].center();
        let (cx, cy) = (x as i32 / 128, y as i32 / 128);
        let mut out = Vec::new();
        for v in cy - 1..=cy + 1 {
            for u in cx - 1..=cx + 1 {
                if let Some(ids) = self.grid.get(&(u, v)) {
                    for &j in ids {
                        if j == i {
                            continue;
                        }
                        let (a, b) = self.parts[j].center();
                        let dist = (a - x).hypot(b - y);
                        if dist <= 128. {
                            out.push(Neighbor {
                                id: j,
                                x: a - x,
                                y: b - y,
                                dist,
                            });
                        }
                    }
                }
            }
        }
        out.sort_unstable_by_key(|p| p.id);
        out
    }

    /// The candidate counts towards four centers but cannot serve as its own anchor.
    /// Always consult raw scores, never the result for a previously accepted group.
    pub(super) fn supported(&self, i: usize, scores: &[f32]) -> bool {
        let mut near = self.near(i);
        near.retain(|p| scores[p.id] >= 0.95);
        if near.len() < 3 {
            return false;
        }
        ANGLES.iter().any(|&(c, s)| {
            let (mut low, mut high, mut count, mut anchor) = (0f32, 0f32, 1, false);
            for p in &near {
                if (p.x * s - p.y * c).abs() <= 6. {
                    count += 1;
                    anchor |= scores[p.id] >= 0.975;
                    let t = p.x * c + p.y * s;
                    low = low.min(t);
                    high = high.max(t);
                }
            }
            count >= 4 && high - low >= 64. && anchor
        })
    }

    fn line_features(&self, i: usize, f: &mut [f32]) -> [f32; N] {
        let mut near = self.near(i);
        let mut support = [0f32; N];
        if near.is_empty() {
            return support;
        }
        let mut best = -1f32;
        let mut min_side = 0f32;
        let mut span_best = 0.;
        let mut best_idx = 0;
        let mut similar_best = 0.;
        let mut aligned = false;
        let mut num = 0;
        let mut periodic = 0.;
        let mut points = Vec::with_capacity(near.len() + 1);
        for (j, &(c, s)) in ANGLES.iter().enumerate() {
            let (mut a, mut b, mut simil) = (0f32, 0f32, 0f32);
            let (mut lo, mut hi) = (0f32, 0f32);
            points.clear();
            points.push(0.);
            for p in &near {
                let t = p.x * c + p.y * s;
                let d = (p.x * s - p.y * c).abs();
                let wt = (-0.5 * (d / 5.).powi(2)).exp();
                support[j] += wt;
                if t < 0. {
                    a += wt;
                } else if t > 0. {
                    b += wt;
                }
                let ratio = (self.parts[p.id].pixels.len() as f32
                    / self.parts[i].pixels.len() as f32)
                    .sqrt();
                simil += wt * ratio.min(ratio.recip());
                if d <= 6. {
                    lo = lo.min(t);
                    hi = hi.max(t);
                    points.push(t);
                }
            }
            let span = hi - lo;
            aligned |= points.len() >= 4 && span >= 64.;
            min_side = min_side.max(a.min(b));
            let score = support[j] * (span / 64.).min(1.);
            if score > best {
                best = score;
                best_idx = j;
                span_best = span;
                similar_best = simil;
                num = points.len() - 1;
                periodic = if num < 2 {
                    0.
                } else {
                    points.sort_unstable_by(f32::total_cmp);
                    let avg = span / num as f32;
                    let var = points
                        .windows(2)
                        .map(|p| (p[1] - p[0] - avg).powi(2))
                        .sum::<f32>()
                        / num as f32;
                    avg / (var.sqrt() + avg + 0.01)
                };
            }
        }
        let count = near.len() as f32;
        near.sort_by(|x, y| x.dist.total_cmp(&y.dist));
        near.truncate(12);
        let (mut turn, mut opposite) = (0f32, -1f32);
        for a in &near {
            for b in &near {
                let dot = -(a.x * b.x + a.y * b.y) / (a.dist.max(0.1) * b.dist.max(0.1));
                opposite = opposite.max(dot);
                let similar = a.dist.min(b.dist) / a.dist.max(b.dist).max(0.1);
                turn = turn.max(((dot - 0.3) / 0.6).clamp(0., 1.) * similar);
            }
        }
        let avg = support.iter().sum::<f32>() / N as f32;
        f.copy_from_slice(&[
            count.ln_1p(),
            near[0].dist.ln_1p(),
            (num as f32).ln_1p(),
            span_best / 128.,
            (support[best_idx] - avg) / count.sqrt(),
            support[best_idx] / count,
            min_side.ln_1p(),
            periodic,
            turn,
            opposite,
            similar_best.ln_1p(),
            f32::from(aligned),
        ]);
        support
    }
}

fn sample(tone: &[f32], mask: &[bool], size: (usize, usize), x: f32, y: f32) -> Option<f32> {
    let (w, h) = size;
    let at = |x, y| reflect(y, h) * w + reflect(x, w);
    if mask[at(x.round_ties_even() as isize, y.round_ties_even() as isize)] {
        return None;
    }
    // cv::remap uses a 32-step interpolation table.
    let x = (x * 32.).round_ties_even() / 32.;
    let y = (y * 32.).round_ties_even() / 32.;
    let (u, v) = (x.floor() as isize, y.floor() as isize);
    let (a, b) = (x - x.floor(), y - y.floor());
    let row = |j| tone[at(u, j)] * (1. - a) + tone[at(u + 1, j)] * a;
    Some(row(v) * (1. - b) + row(v + 1) * b)
}

#[derive(Default, Copy, Clone)]
struct Profile {
    sum: f32,
    count: usize,
}
impl Profile {
    fn add(&mut self, v: f32) {
        self.sum += v;
        self.count += 1;
    }
    fn mean(self) -> f32 {
        self.sum / self.count.max(3) as f32
    }
}
fn contrast(p: [Profile; 2]) -> (f32, f32, f32) {
    let (a, b) = (p[0].mean(), p[1].mean());
    (
        a.min(b).max((-a).min(-b)).max(0.),
        a.min(b).max(0.),
        a.abs().max(b.abs()),
    )
}

pub(super) fn extract(
    index: &Index<'_>,
    i: usize,
    tone: &[f32],
    mask: &[bool],
    size: (usize, usize),
    f: &mut [f32],
) {
    let support = index.line_features(i, &mut f[..12]);
    let part = &index.parts[i];
    let (cx, cy) = part.center();
    let radius = 0.5 * (part.w as f32).hypot(part.h as f32);
    let mut peaks = [[0f32; 5]; 3];
    let (mut strongest, mut joint, mut direction) = (-1f32, 0f32, 0);
    for (j, &(c, s)) in ANGLES.iter().enumerate() {
        let mut step = [[Profile::default(); 2]; 3];
        let mut ridge = step;
        for side in 0..2 {
            for gap in [3., 8., 16., 30., 50.] {
                let t = if side == 0 {
                    radius + gap
                } else {
                    -radius - gap
                };
                let read =
                    |d: f32| sample(tone, mask, size, cx + t * c - d * s, cy + t * s + d * c);
                let center = read(0.);
                for (u, d) in [3., 6., 12.].into_iter().enumerate() {
                    if let (Some(a), Some(b)) = (read(-d), read(d)) {
                        step[u][side].add(b - a);
                        if let Some(m) = center {
                            ridge[u][side].add(m - 0.5 * (a + b));
                        }
                    }
                }
            }
        }
        for u in 0..3 {
            let (edge, _, one) = contrast(step[u]);
            let (line, bright, _) = contrast(ridge[u]);
            let p = &mut peaks[u];
            p[0] = p[0].max(edge);
            p[1] = p[1].max(one);
            p[2] += edge;
            p[3] = p[3].max(bright);
            p[4] = p[4].max(line);
            if u == 2 {
                let strength = edge.max(line);
                if strength > strongest {
                    strongest = strength;
                    direction = j;
                }
                joint = joint.max(support[j] * strength);
            }
        }
    }
    let log = |v: f32| (20. * v).ln_1p();
    for (j, [high, one, total, bright, ridge]) in peaks.into_iter().enumerate() {
        let k = 12 + 6 * j;
        f[k..k + 6].copy_from_slice(&[
            log(high),
            high / (0.02 + one),
            high / (0.02 + total / N as f32),
            log(bright),
            log(ridge),
            log(one),
        ]);
    }
    f[30] = log(joint);
    f[31] = support[direction] / (support.into_iter().fold(0., f32::max) + 0.1);
}
