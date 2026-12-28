//! Qwen4 shared expert, evaluated on the same normalized input as the router.
use super::gguf::Index;
use qrox::q8::{matvec, Block};
use std::io::{self, Read, Seek};

// Nonnegative FP32 to FP16, round-to-nearest-even, including subnormals.
fn scale_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    if bits >= 0x47800000 {
        return 0x7c00;
    }
    if bits < 0x38800000 {
        return (x * 16777216.).round_ties_even() as u16;
    }
    ((bits - 0x38000000 + 0xfff + ((bits >> 13) & 1)) >> 13) as u16
}
pub fn quant(x: &[f32; 32]) -> Block {
    let d = x.iter().fold(0f32, |v, t| v.max(t.abs())) / 127.;
    let inv = if d == 0. { 0. } else { d.recip() };
    Block {
        scale: scale_bits(d).to_le_bytes(),
        values: x.map(|v| (v * inv).round() as i8),
    }
}
pub struct Shared {
    gate: Vec<Block>,
    up: Vec<Block>,
    down: Vec<Block>,
    router: Vec<f32>,
}
impl Shared {
    pub fn load(idx: &Index, r: &mut (impl Read + Seek), layer: u32) -> io::Result<Self> {
        let name = |part: &str| format!("blk.{layer}.ffn_{part}_shexp.weight");
        let (_, raw) = idx.load(r, &name("gate_inp"), None, [2048, 1, 1, 1])?;
        let router = raw
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect();
        let mut read = |part: &str, w, h| {
            let m = idx.q8(r, &name(part))?;
            if (m.width, m.rows) != (w, h) {
                return Err(io::Error::from(io::ErrorKind::InvalidData));
            }
            Ok(m.blocks)
        };
        Ok(Self {
            router,
            gate: read("gate", 2048, 512)?,
            up: read("up", 2048, 512)?,
            down: read("down", 512, 2048)?,
        })
    }
    pub fn add(&self, x: &[f32; 2048], out: &mut [f32; 2048]) {
        let p = self.router.iter().zip(x).map(|(w, x)| w * x).sum::<f32>();
        let p = 1. / (1. + (-p).exp());
        let input: [Block; 64] = std::array::from_fn(|i| quant(&x.as_chunks::<32>().0[i]));
        let (mut a, mut b, mut y) = ([0.; 512], [0.; 512], [0.; 2048]);
        assert!(matvec(&self.gate, &input, &mut a));
        assert!(matvec(&self.up, &input, &mut b));
        for (g, u) in a.iter_mut().zip(b) {
            *g = *g / (1. + (-*g).exp()) * u;
        }
        let h: [Block; 16] = std::array::from_fn(|i| quant(&a.as_chunks::<32>().0[i]));
        assert!(matvec(&self.down, &h, &mut y));
        for (o, v) in out.iter_mut().zip(y) {
            *o += p * v;
        }
    }
}
#[test]
fn half_scales() {
    for i in 0u16..0x7c00 {
        assert_eq!(scale_bits(qrox::q8::half(i.to_le_bytes())), i);
    }
    assert_eq!(scale_bits(65520.), 0x7c00);
    assert_eq!(scale_bits(1. + 1. / 2048.), 0x3c00);
    assert_eq!(scale_bits(1. + 3. / 2048.), 0x3c02);
    assert_eq!(quant(&[0.; 32]).values, [0; 32]);
    let mut x = [127.; 32];
    x[1] = -0.5;
    assert_eq!(quant(&x).values[1], -1);
}
