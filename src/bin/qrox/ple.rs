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
    history: std::collections::VecDeque<Vec<f32>>,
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
        if c.history.len() == 9 {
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
