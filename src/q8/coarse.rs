//! Four-bit upper half of Q8_0 rows with a proven distance to the full score.
//!
//! Every weight is split as `v = STEP * h + e`, `h` in -8..=7. Only `h` is
//! stored. Cauchy-Schwarz bounds the omitted `e` part, so a caller can discard
//! rows that cannot win and score the others from the original weights.
extern crate std;
use super::{half, Block};

const STEP: i32 = 17;
/// Covers f32 rounding of both the coarse and the full score. Each uses fewer
/// than 80 roundings, i.e. less than 80 * 2^-24 < 5e-6 of the norm product.
const ROUNDING: f64 = 2e-5;

/// Sixteen rows of `B` blocks. Nibbles are ordered for four-byte dot products.
#[repr(C, align(64))]
pub struct Panel<const B: usize> {
    nibbles: [[u8; 256]; B],
    scales: [[[u8; 2]; 16]; B],
    /// Multiply by the input norm to bound |full - coarse|.
    pub radius: [f32; 16],
}

/// One activation block.
#[derive(Clone, Copy)]
pub struct Input {
    groups: [[i8; 4]; 8],
    bias: i32,
    factor: f32,
}
impl Input {
    pub fn new(x: &Block) -> Self {
        Self {
            groups: core::array::from_fn(|g| core::array::from_fn(|k| x.values[4 * g + k])),
            bias: -8 * x.values.iter().map(|&v| v as i32).sum::<i32>(),
            factor: STEP as f32 * half(x.scale),
        }
    }
}

fn round_up(v: f64) -> f32 {
    let f = v as f32;
    if (f as f64) < v {
        f.next_up()
    } else {
        f
    }
}

/// Euclidean norm of the dequantized activation, never rounded down.
pub fn norm(x: &[Block]) -> f32 {
    let sum: f64 = x
        .iter()
        .map(|b| {
            let d = half(b.scale) as f64;
            let n: i32 = b.values.iter().map(|&v| (v as i32).pow(2)).sum();
            d * d * n as f64
        })
        .sum();
    round_up(sum.sqrt() * (1. + 1e-12))
}

impl<const B: usize> Panel<B> {
    /// Packs exactly sixteen complete rows. Non-finite scales are rejected.
    pub fn pack(rows: &[Block]) -> Option<Self> {
        if B == 0 || rows.len() != 16 * B || rows.iter().any(|b| !half(b.scale).is_finite()) {
            return None;
        }
        let mut p = Self {
            nibbles: [[0; 256]; B],
            scales: [[[0; 2]; 16]; B],
            radius: [0.; 16],
        };
        for (r, row) in rows.chunks_exact(B).enumerate() {
            let (mut omitted, mut full) = (0f64, 0f64);
            for (b, block) in row.iter().enumerate() {
                p.scales[b][r] = block.scale;
                let d = half(block.scale) as f64;
                let (mut e2, mut v2) = (0, 0);
                for (i, &v) in block.values.iter().enumerate() {
                    let v = v as i32;
                    let h = (v + 8).div_euclid(STEP).clamp(-8, 7);
                    e2 += (v - STEP * h).pow(2);
                    v2 += v * v;
                    let group = i / 4;
                    p.nibbles[b][group / 2 * 64 + r * 4 + i % 4] |=
                        ((h + 8) as u8) << (group % 2 * 4);
                }
                omitted += d * d * e2 as f64;
                full += d * d * v2 as f64;
            }
            let e = omitted.sqrt();
            p.radius[r] = round_up(e + ROUNDING * (full.sqrt() + e));
        }
        Some(p)
    }

    /// Scores N activations while reading the panel once.
    #[inline]
    pub fn score<const N: usize>(&self, x: &[[Input; N]; B], out: &mut [[f32; 16]; N]) {
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512vnni",
            target_feature = "avx512vl",
            target_feature = "f16c",
            target_feature = "fma"
        ))]
        return self.score512(x, out);
        #[cfg(not(all(
            target_arch = "x86_64",
            target_feature = "avx512vnni",
            target_feature = "avx512vl",
            target_feature = "f16c",
            target_feature = "fma"
        )))]
        self.portable(x, out)
    }

    #[allow(dead_code)]
    fn portable<const N: usize>(&self, x: &[[Input; N]; B], out: &mut [[f32; 16]; N]) {
        *out = [[0.; 16]; N];
        for (b, columns) in x.iter().enumerate() {
            let scales = self.scales[b].map(half);
            for (x, y) in columns.iter().zip(&mut *out) {
                let mut sums = [x.bias; 16];
                for (pair, bytes) in self.nibbles[b].as_chunks::<64>().0.iter().enumerate() {
                    let (lo, hi) = (x.groups[2 * pair], x.groups[2 * pair + 1]);
                    for (sum, w) in sums.iter_mut().zip(bytes.as_chunks::<4>().0) {
                        for k in 0..4 {
                            *sum += (w[k] & 15) as i32 * lo[k] as i32
                                + (w[k] >> 4) as i32 * hi[k] as i32;
                        }
                    }
                }
                for r in 0..16 {
                    y[r] += sums[r] as f32 * (x.factor * scales[r]);
                }
            }
        }
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512vl",
        target_feature = "f16c",
        target_feature = "fma"
    ))]
    #[inline(always)]
    fn score512<const N: usize>(&self, x: &[[Input; N]; B], out: &mut [[f32; 16]; N]) {
        use core::arch::x86_64::*;
        // The panel is 64-byte aligned and all arrays have fixed sizes.
        // Nibbles are 0..=15, so four products per lane cannot saturate.
        unsafe {
            let mask = _mm512_set1_epi8(15);
            let mut acc = [_mm512_setzero_ps(); N];
            for b in 0..B {
                let mut sums: [__m512i; N] =
                    core::array::from_fn(|c| _mm512_set1_epi32(x[b][c].bias));
                for pair in 0..4 {
                    let w = _mm512_load_si512(self.nibbles[b].as_ptr().add(64 * pair).cast());
                    let lo = _mm512_and_si512(w, mask);
                    let hi = _mm512_and_si512(_mm512_srli_epi32::<4>(w), mask);
                    for c in 0..N {
                        let g = &x[b][c].groups;
                        let a = _mm512_set1_epi32(i32::from_ne_bytes(g[2 * pair].map(|v| v as u8)));
                        let z =
                            _mm512_set1_epi32(i32::from_ne_bytes(g[2 * pair + 1].map(|v| v as u8)));
                        sums[c] = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(sums[c], lo, a), hi, z);
                    }
                }
                let scales = _mm512_cvtph_ps(_mm256_loadu_si256(self.scales[b].as_ptr().cast()));
                for c in 0..N {
                    let f = _mm512_mul_ps(_mm512_set1_ps(x[b][c].factor), scales);
                    acc[c] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(sums[c]), f, acc[c]);
                }
            }
            for c in 0..N {
                _mm512_storeu_ps(out[c].as_mut_ptr(), acc[c]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::vec::Vec;

    fn blocks(n: usize, seed: &mut u32) -> Vec<Block> {
        let mut next = || {
            *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            *seed >> 16
        };
        (0..n)
            .map(|_| Block {
                scale: (0x1400 + (next() % 0x1800) as u16).to_le_bytes(),
                values: core::array::from_fn(|_| next() as i8),
            })
            .collect()
    }

    #[test]
    fn full_scores_stay_inside_the_radius() {
        let mut seed = 7;
        for round in 0..200 {
            let mut w = blocks(16 * 4, &mut seed);
            let mut x = blocks(3 * 4, &mut seed);
            if round % 4 == 1 {
                // Extremes, including -128, in weights and activations.
                for (i, b) in w.iter_mut().chain(&mut x).enumerate() {
                    b.values = [[-128, 127, 8, -9][(i + round) % 4]; 32];
                }
            }
            if round % 4 == 2 {
                // Align the activation with the omitted part of row 5.
                for b in 0..4 {
                    x[b].values = w[5 * 4 + b].values.map(|v| {
                        let v = v as i32;
                        ((v - STEP * (v + 8).div_euclid(STEP).clamp(-8, 7)) * 8) as i8
                    });
                    x[b].scale = w[5 * 4 + b].scale;
                }
            }
            let p = Panel::<4>::pack(&w).unwrap();
            let input: [[Input; 3]; 4] =
                core::array::from_fn(|b| core::array::from_fn(|c| Input::new(&x[c * 4 + b])));
            let mut got = [[0.; 16]; 3];
            p.score(&input, &mut got);
            let mut plain = got;
            p.portable(&input, &mut plain);
            for c in 0..3 {
                let column = &x[c * 4..][..4];
                let mut full = [0.; 16];
                assert!(crate::q8::matvec(&w, column, &mut full));
                let n = norm(column);
                for r in 0..16 {
                    let limit = p.radius[r] as f64 * n as f64;
                    for coarse in [got[c][r], plain[c][r]] {
                        assert!((full[r] as f64 - coarse as f64).abs() <= limit);
                    }
                }
            }
        }
    }

    #[test]
    fn rejects_partial_and_non_finite_panels() {
        let mut w = blocks(16, &mut 3);
        assert!(Panel::<1>::pack(&w[..15]).is_none());
        w[9].scale = 0x7c00u16.to_le_bytes();
        assert!(Panel::<1>::pack(&w).is_none());
        assert_eq!(core::mem::size_of::<Panel<64>>(), 64 * 288 + 64);
    }
}
