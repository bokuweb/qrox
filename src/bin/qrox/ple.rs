//! Qwen4 text input. Hash the preceding two tokens and inject PLE before blk.1.
use super::{
    gguf::{Index, Ngrams},
    linear::Residual,
    qsa::dot,
};
use std::io::{self, Read, Seek};

pub(super) fn rows(cfg: &Ngrams, ids: &[u64]) -> [u64; 16] {
    let mut it = ids.iter().rev().copied();
    let current = it.next().unwrap();
    let prev = it.next().unwrap_or(cfg.eos);
    let older = if prev == cfg.eos {
        cfg.eos
    } else {
        it.next().unwrap_or(cfg.eos)
    };
    let two = current.wrapping_mul(cfg.mult[0]) ^ prev.wrapping_mul(cfg.mult[1]);
    let three = two ^ older.wrapping_mul(cfg.mult[2]);
    std::array::from_fn(|i| cfg.offset[i] + (if i < 8 { two } else { three }) % cfg.size[i])
}

pub fn gather(
    cfg: &Ngrams,
    idx: &Index,
    r: &mut (impl Read + Seek),
    ids: &[u64],
) -> io::Result<[f32; 2048]> {
    let mut emb = [0.; 2048];
    for (x, row) in emb.chunks_exact_mut(128).zip(rows(cfg, ids)) {
        x.copy_from_slice(&idx.ple(r, row)?);
    }
    Ok(emb)
}

pub struct Layer {
    key: Vec<f32>,
    value: Vec<f32>,
    kn: Vec<f32>,
    qn: Vec<f32>,
    cn: Vec<f32>,
    conv: Vec<f32>,
}
fn norm(x: &[f32], w: &[f32]) -> [f32; 2048] {
    let ss = x.iter().map(|v| (*v * *v) as f64).sum::<f64>();
    let inv = ((ss / 2048.) as f32 + 1e-6).sqrt().recip();
    std::array::from_fn(|i| x[i] * inv * w[i])
}
#[derive(Default, Clone)]
pub struct State {
    pub(super) draft_width: usize,
    history: std::collections::VecDeque<Vec<f32>>,
}
#[cfg(feature = "runtime")]
impl State {
    pub(super) fn commit(&mut self, mut before: Self, keep: usize) {
        // Newest first. A wide draft temporarily retains every position
        // so a rejection can land anywhere in the verification window.
        let width = if self.draft_width == 0 {
            6
        } else {
            self.draft_width
        };
        self.draft_width = 0;
        self.history.drain(..width - keep);
        self.history.truncate(keep.min(9));
        before.history.truncate(9usize.saturating_sub(keep));
        self.history.append(&mut before.history);
    }
}
// The table rows determine both projections. Residual gating and history
// are sequence dependent and must run even on a hit.
#[cfg(feature = "runtime")]
#[derive(Default)]
pub(super) struct ProjectionCache {
    entries: std::collections::HashMap<[u64; 16], std::sync::Arc<[f32]>>,
    order: std::collections::VecDeque<[u64; 16]>,
    pub hits: usize,
    pub misses: usize,
    pub passes: usize,
}

#[cfg(feature = "runtime")]
impl ProjectionCache {
    const LIMIT: usize = 512;

    pub fn project<const N: usize>(
        &mut self,
        layer: &Layer,
        states: &mut [State],
        xs: [&mut Residual; N],
        emb: [&[f32; 2048]; N],
        ids: [[u64; 16]; N],
    ) {
        use rayon::prelude::*;
        assert!(states.len() == 1 || states.len() == N);
        let mut pending = Vec::with_capacity(N);
        let found = ids.each_ref().map(|id| self.entries.get(id).cloned());
        for i in 0..N {
            if found[i].is_none() && !ids[..i].contains(&ids[i]) {
                pending.push(i);
            }
        }
        self.hits += N - pending.len();
        self.misses += pending.len();
        if !pending.is_empty() {
            self.passes += 1;
            let width = pending.len();
            let mut out = vec![0.; 10240 * width];
            let (keys, values) = out.split_at_mut(8192 * width);
            let project = |dst: &mut [f32], weights: &[f32]| {
                dst.par_chunks_mut(64 * width)
                    .zip(weights.par_chunks(64 * 2048))
                    .for_each(|(dst, rows)| {
                        for (y, row) in dst.chunks_exact_mut(width).zip(rows.chunks_exact(2048)) {
                            for (v, &i) in y.iter_mut().zip(&pending) {
                                *v = dot(row, emb[i]);
                            }
                        }
                    });
            };
            project(keys, &layer.key);
            project(values, &layer.value);
            for (column, &i) in pending.iter().enumerate() {
                if self.order.len() == Self::LIMIT {
                    self.entries.remove(&self.order.pop_front().unwrap());
                }
                let result = out[column..].iter().step_by(width).copied().collect();
                self.entries.insert(ids[i], result);
                self.order.push_back(ids[i]);
            }
        }
        // A previously found row may have been evicted by a miss in this batch.
        for (i, x) in xs.into_iter().enumerate() {
            let row = found[i].as_ref().unwrap_or_else(|| &self.entries[&ids[i]]);
            let (key, value) = row.split_at(8192);
            layer.inject(&mut states[i % states.len()], x, key, value);
        }
    }
}

impl Layer {
    pub fn load(idx: &Index, r: &mut (impl Read + Seek)) -> io::Result<Self> {
        let mut weights = |kind: &str| -> io::Result<Vec<f32>> {
            let (_, raw) = idx.load(
                r,
                &format!("blk.1.ple_norm_{kind}.weight"),
                None,
                [8192, 1, 1, 1],
            )?;
            Ok(raw
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(f32::from_le_bytes)
                .collect())
        };
        Ok(Self {
            kn: weights("key")?,
            qn: weights("query")?,
            cn: weights("conv")?,
            key: idx.bf16(r, "blk.1.ple_key.weight", 8192)?,
            value: idx.bf16(r, "blk.1.ple_value.weight", 2048)?,
            conv: idx.conv(r)?,
        })
    }
    pub fn step(&self, c: &mut State, res: &mut Residual, emb: &[f32; 2048]) {
        let project = |w: &[f32]| {
            w.chunks_exact(2048)
                .map(|row| dot(row, emb))
                .collect::<Vec<_>>()
        };
        let key = project(&self.key);
        let v = project(&self.value);
        self.inject(c, res, &key, &v);
    }
    pub fn step6(&self, states: &mut [State; 6], x: &mut [Residual], emb: &[[f32; 2048]; 6]) {
        let project = |w: &[f32]| {
            let mut y: [Vec<f32>; 6] = std::array::from_fn(|_| Vec::with_capacity(w.len() / 2048));
            for row in w.chunks_exact(2048) {
                for i in 0..6 {
                    y[i].push(dot(row, &emb[i]));
                }
            }
            y
        };
        let keys = project(&self.key);
        let values = project(&self.value);
        for i in 0..6 {
            self.inject(&mut states[i], &mut x[i], &keys[i], &values[i])
        }
    }
    // Share the 80 MiB of projection weights across positions. Only inject
    // after projection, in sequence order, because the convolution has memory.
    #[cfg(feature = "runtime")]
    pub(super) fn project_batch<const N: usize>(
        &self,
        states: &mut [State],
        xs: [&mut Residual; N],
        emb: [&[f32; 2048]; N],
    ) {
        use rayon::prelude::*;
        assert!(states.len() == 1 || states.len() == N);
        let project = |w: &[f32]| {
            let mut out = vec![[0.; N]; w.len() / 2048];
            out.par_chunks_mut(64)
                .zip(w.par_chunks(64 * 2048))
                .for_each(|(dst, rows)| {
                    for (y, row) in dst.iter_mut().zip(rows.chunks_exact(2048)) {
                        *y = std::array::from_fn(|i| dot(row, emb[i]));
                    }
                });
            out
        };
        let keys = project(&self.key);
        let values = project(&self.value);
        let mut key = vec![0.; 8192];
        let mut value = [0.; 2048];
        for (i, x) in xs.into_iter().enumerate() {
            for (v, row) in key.iter_mut().zip(&keys) {
                *v = row[i];
            }
            for (v, row) in value.iter_mut().zip(&values) {
                *v = row[i];
            }
            let slot = i % states.len();
            self.inject(&mut states[slot], x, &key, &value);
        }
    }
    fn inject(&self, c: &mut State, res: &mut Residual, key: &[f32], v: &[f32]) {
        let mut now = Vec::with_capacity(8192);
        for (h, x) in res.iter_mut().enumerate() {
            let range = h * 2048..(h + 1) * 2048;
            let k = norm(&key[range.clone()], &self.kn[range.clone()]);
            let q = norm(x, &self.qn[range.clone()]);
            let s = dot(&k, &q) / 2048f32.sqrt();
            let z = if s == 0. {
                0.
            } else {
                s.abs().max(1e-6).sqrt().copysign(s)
            };
            let gate = (1. + (-z).exp()).recip();
            let gated: [f32; 2048] = std::array::from_fn(|i| v[i] * gate);
            let y = norm(&gated, &self.cn[range]);
            now.extend_from_slice(&y);
            for i in 0..2048 {
                let j = 2048 * h + i;
                let w = &self.conv[4 * j..][..4];
                let mut a = 0.;
                for (t, lag) in [9, 6, 3].into_iter().enumerate() {
                    if let Some(past) = c.history.get(lag - 1) {
                        a += w[t] * past[j]
                    }
                }
                a += w[3] * y[i];
                x[i] += gated[i] + a / (1. + (-a).exp());
            }
        }
        if c.draft_width == 0 && c.history.len() == 9 {
            c.history.pop_back();
        }
        c.history.push_front(now);
    }
}

#[test]
fn eos_cuts_history() {
    let cfg = Ngrams {
        mult: [7, 11, 13],
        offset: [0; 16],
        size: [101; 16],
        eos: 9,
    };
    assert_eq!(rows(&cfg, &[3]), rows(&cfg, &[1, 9, 3]));
    assert_eq!(rows(&cfg, &[2, 3]), rows(&cfg, &[9, 2, 3]));
    assert_eq!(rows(&cfg, &[1, 2, 3])[0], 21 ^ 22);
    assert_eq!(rows(&cfg, &[1, 2, 3])[8], 21 ^ 22 ^ 13);
}

#[cfg(feature = "runtime")]
#[test]
#[ignore = "requires Qwen4 UD-Q4_K_M first shard, set QROX_FIRST_SHARD"]
fn projected_rows_match_serial_across_convolution_history() {
    use std::fs::File;
    use std::io::BufReader;
    rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .stack_size(8 << 20)
        .build()
        .unwrap()
        .install(|| {
            let file = File::open(std::env::var_os("QROX_FIRST_SHARD").unwrap()).unwrap();
            let mut r = BufReader::new(file);
            let idx = Index::scan(&mut r).unwrap();
            let layer = Layer::load(&idx, &mut r).unwrap();
            for count in [1, 6] {
                let mut refs: [State; 6] = Default::default();
                let mut states: [State; 6] = Default::default();
                for t in 0..(2 * count) {
                    let emb: [_; 6] = std::array::from_fn(|i| super::gdn::sample(6 * t + i));
                    let mut expected: [Residual; 6] = emb.map(|row| [row; 4]);
                    let mut actual = expected;
                    for i in 0..6 {
                        layer.step(&mut refs[i % count], &mut expected[i], &emb[i]);
                    }
                    layer.project_batch(&mut states[..count], actual.each_mut(), emb.each_ref());
                    assert!(
                        expected == actual,
                        "residuals diverged at step {t}, {count} streams"
                    );
                    for i in 0..count {
                        assert!(refs[i].history == states[i].history);
                    }
                }
            }
        });
}

#[cfg(all(test, feature = "runtime"))]
#[test]
fn partial_commit_preserves_nine_most_recent_embeddings() {
    let history = |n: usize| State {
        draft_width: 0,
        history: (0..n).rev().take(9).map(|i| vec![i as f32]).collect(),
    };
    for n in 0..15 {
        for width in [2, 3, 4, 5, 12, 18, 24, 30, 36, 72] {
            for keep in 1..=width {
                let mut state = history(n);
                state.draft_width = width;
                for i in n..n + width {
                    state.history.push_front(vec![i as f32]);
                }
                state.commit(history(n), keep);
                assert_eq!(state.draft_width, 0);
                assert_eq!(state.history, history(n + keep).history);
            }
        }
        for keep in 1..=6 {
            let mut state = history(n + 6);
            state.commit(history(n), keep);
            assert_eq!(state.history, history(n + keep).history);
        }
    }
}

#[cfg(all(test, feature = "runtime"))]
#[test]
#[ignore = "requires QROX_FIRST_SHARD, run in release mode"]
fn profile_projection_cache() {
    use std::time::Instant;
    fn run<const N: usize>(layer: &Layer, streams: usize, fresh: usize) {
        let mut refs: [State; N] = std::array::from_fn(|_| State::default());
        let mut states = refs.clone();
        let mut cache = ProjectionCache::default();
        let mut elapsed = [Vec::new(), Vec::new()];
        for t in 0..25 {
            let ids: [_; N] = std::array::from_fn(|i| {
                let k = if i < fresh { N + N * t + i } else { i % 2 };
                [k as u64; 16]
            });
            let emb = ids.map(|id| super::gdn::sample(id[0] as usize));
            let mut x: [Residual; N] = std::array::from_fn(|i| [super::gdn::sample(t + i); 4]);
            let mut y = x;
            for mode in [t % 2, 1 - t % 2] {
                let start = Instant::now();
                if mode == 0 {
                    layer.project_batch(&mut refs[..streams], x.each_mut(), emb.each_ref());
                } else {
                    cache.project(
                        layer,
                        &mut states[..streams],
                        y.each_mut(),
                        emb.each_ref(),
                        ids,
                    );
                }
                if t > 0 {
                    elapsed[mode].push(start.elapsed().as_micros());
                }
            }
            for i in 0..N {
                assert!(x[i]
                    .as_flattened()
                    .iter()
                    .zip(y[i].as_flattened())
                    .all(|(a, b)| a.to_bits() == b.to_bits()));
                assert!(refs[i].history == states[i].history);
            }
        }
        assert_eq!(cache.misses, fresh * 25 + (N - fresh).min(2));
        assert_eq!(cache.hits + cache.misses, N * 25);
        if N > 1 {
            // An insertion evicts the oldest key while lane zero still needs it.
            let oldest = cache.order[0];
            while cache.order.len() < ProjectionCache::LIMIT {
                let filler = [1000 + cache.order.len() as u64; 16];
                cache.order.push_back(filler);
                cache.entries.insert(filler, cache.entries[&oldest].clone());
            }
            let mut ids = [[999; 16]; N];
            ids[0] = oldest;
            let emb = ids.map(|id| super::gdn::sample(id[0] as usize));
            let mut x = emb.map(|e| [e; 4]);
            let mut y = x;
            layer.project_batch(&mut refs[..streams], x.each_mut(), emb.each_ref());
            cache.project(
                layer,
                &mut states[..streams],
                y.each_mut(),
                emb.each_ref(),
                ids,
            );
            assert!(!cache.entries.contains_key(&oldest));
            assert_eq!(cache.entries.len(), ProjectionCache::LIMIT);
            assert!(x == y);
        }
        let [plain, cached] = elapsed.map(|mut v| {
            v.sort_unstable();
            (v[11] + v[12]) / 2
        });
        println!("ple n={N} streams={streams} fresh={fresh} plain_us={plain} cached_us={cached}");
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .stack_size(8 << 20)
        .build()
        .unwrap()
        .install(|| {
            let file = std::fs::File::open(std::env::var_os("QROX_FIRST_SHARD").unwrap()).unwrap();
            let mut r = std::io::BufReader::new(file);
            let idx = Index::scan(&mut r).unwrap();
            let layer = Layer::load(&idx, &mut r).unwrap();
            // Reject four speculative positions, then reuse their projections
            // with a different residual and a shorter convolution history.
            let mut cache = ProjectionCache::default();
            let mut state = State::default();
            let rows: [_; 6] = std::array::from_fn(|i| super::gdn::sample(i));
            let mut draft = rows.map(|row| [row; 4]);
            let ids = std::array::from_fn(|i| [i as u64; 16]);
            cache.project(
                &layer,
                std::slice::from_mut(&mut state),
                draft.each_mut(),
                rows.each_ref(),
                ids,
            );
            state.commit(State::default(), 2);
            let mut reference = State::default();
            for i in 0..2 {
                layer.step(&mut reference, &mut [rows[i]; 4], &rows[i]);
            }
            for i in 2..6 {
                let mut actual = [super::gdn::sample(100 + i); 4];
                let mut expected = actual;
                layer.step(&mut reference, &mut expected, &rows[i]);
                cache.project(
                    &layer,
                    std::slice::from_mut(&mut state),
                    [&mut actual],
                    [&rows[i]],
                    [ids[i]],
                );
                assert!(actual == expected && reference.history == state.history);
            }
            assert_eq!((cache.hits, cache.passes), (4, 1));
            for fresh in [1, 0] {
                run::<1>(&layer, 1, fresh);
            }
            for fresh in [6, 3, 0] {
                run::<6>(&layer, 1, fresh);
                run::<6>(&layer, 6, fresh);
            }
        });
}
