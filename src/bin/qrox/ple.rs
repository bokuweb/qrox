//! Qwen4 text input. Hash the preceding two tokens and inject PLE before blk.1.
use super::{
    gguf::{Index, Ngrams},
    linear::Residual,
    qsa::dot,
};
use std::io::{self, Read, Seek};

fn rows(cfg: &Ngrams, ids: &[u64]) -> [u64; 16] {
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
        // so a rejection can land anywhere in the 36-token window.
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
        for width in [4, 5, 12, 18, 24, 30, 36] {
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
