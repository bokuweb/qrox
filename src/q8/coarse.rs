//! Four- to six-bit approximation of Q8_0 rows with a proven distance to the full score.
//!
//! Every weight is split as `v = step * h + e`, with a signed 4- to 6-bit code. Only `h` is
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
pub struct Panel<const B: usize, const BYTES: usize = 256> {
    codes: [[u8; BYTES]; B],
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
            factor: half(x.scale),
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

impl<const B: usize, const BYTES: usize> Panel<B, BYTES> {
    const FIVE: bool = BYTES == 320;
    const SIX: bool = BYTES == 384;
    const STRIDE: i32 = if Self::FIVE {
        8
    } else if Self::SIX {
        4
    } else {
        STEP
    };
    const OFFSET: i32 = if Self::FIVE {
        16
    } else if Self::SIX {
        32
    } else {
        8
    };
    /// Packs exactly sixteen complete rows. Non-finite scales are rejected.
    pub fn pack(rows: &[Block]) -> Option<Self> {
        const { assert!(BYTES == 256 || BYTES == 320 || BYTES == 384) };
        if B == 0 || rows.len() != 16 * B || rows.iter().any(|b| !half(b.scale).is_finite()) {
            return None;
        }
        let mut p = Self {
            codes: [[0; BYTES]; B],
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
                    let h = (v + Self::STRIDE / 2)
                        .div_euclid(Self::STRIDE)
                        .clamp(-Self::OFFSET, Self::OFFSET - 1);
                    e2 += (v - Self::STRIDE * h).pow(2);
                    v2 += v * v;
                    let group = i / 4;
                    let code = (h + Self::OFFSET) as u8;
                    let lane = r * 4 + i % 4;
                    p.codes[b][group / 2 * 64 + lane] |= (code & 15) << (group % 2 * 4);
                    if Self::FIVE {
                        p.codes[b][256 + lane] |= (code >> 4) << group;
                    } else if Self::SIX {
                        // One high plane per four groups of four input bytes.
                        p.codes[b][256 + group / 4 * 64 + lane] |= (code >> 4) << (group % 4 * 2);
                    }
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
                let mut sums = [x.bias * (Self::OFFSET / 8); 16];
                for (pair, bytes) in self.codes[b][..256].as_chunks::<64>().0.iter().enumerate() {
                    let (lo, hi) = (x.groups[2 * pair], x.groups[2 * pair + 1]);
                    for (r, (sum, w)) in sums.iter_mut().zip(bytes.as_chunks::<4>().0).enumerate() {
                        for k in 0..4 {
                            let high = if Self::FIVE {
                                let bits = self.codes[b][256 + r * 4 + k] >> (pair * 2);
                                (bits & 1) | ((bits & 2) << 1)
                            } else if Self::SIX {
                                self.codes[b][256 + pair / 2 * 64 + r * 4 + k] >> (4 * (pair % 2))
                            } else {
                                0
                            };
                            let a = (w[k] & 15) | ((high & 3) << 4);
                            let z = (w[k] >> 4) | ((high & 12) << 2);
                            *sum += a as i32 * lo[k] as i32 + z as i32 * hi[k] as i32;
                        }
                    }
                }
                for r in 0..16 {
                    y[r] += sums[r] as f32 * (x.factor * Self::STRIDE as f32 * scales[r]);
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
        // Unsigned codes are at most 63, so four products per lane cannot saturate.
        unsafe {
            let mask = _mm512_set1_epi8(15);
            let mut acc = [_mm512_setzero_ps(); N];
            for b in 0..B {
                let mut sums: [__m512i; N] =
                    core::array::from_fn(|c| _mm512_set1_epi32(x[b][c].bias * (Self::OFFSET / 8)));
                for pair in 0..4 {
                    let w = _mm512_load_si512(self.codes[b].as_ptr().add(64 * pair).cast());
                    let mut lo = _mm512_and_si512(w, mask);
                    let mut hi = _mm512_and_si512(_mm512_srli_epi32::<4>(w), mask);
                    if Self::FIVE {
                        let upper = _mm512_load_si512(self.codes[b].as_ptr().add(256).cast());
                        let upper = match pair {
                            0 => upper,
                            1 => _mm512_srli_epi32::<2>(upper),
                            2 => _mm512_srli_epi32::<4>(upper),
                            _ => _mm512_srli_epi32::<6>(upper),
                        };
                        let bits = _mm512_set1_epi8(16);
                        lo = _mm512_or_si512(
                            lo,
                            _mm512_and_si512(bits, _mm512_slli_epi32::<4>(upper)),
                        );
                        hi = _mm512_or_si512(
                            hi,
                            _mm512_and_si512(bits, _mm512_slli_epi32::<3>(upper)),
                        );
                    } else if Self::SIX {
                        let upper = _mm512_load_si512(
                            self.codes[b].as_ptr().add(256 + 64 * (pair / 2)).cast(),
                        );
                        let upper = if pair % 2 == 0 {
                            upper
                        } else {
                            _mm512_srli_epi32::<4>(upper)
                        };
                        let bits = _mm512_set1_epi8(48);
                        lo = _mm512_or_si512(
                            lo,
                            _mm512_and_si512(bits, _mm512_slli_epi32::<4>(upper)),
                        );
                        hi = _mm512_or_si512(
                            hi,
                            _mm512_and_si512(bits, _mm512_slli_epi32::<2>(upper)),
                        );
                    }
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
                    let f =
                        _mm512_mul_ps(_mm512_set1_ps(x[b][c].factor * Self::STRIDE as f32), scales);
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
        check_radius::<256>();
        check_radius::<320>();
        check_radius::<384>();
    }

    fn check_radius<const BYTES: usize>() {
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
                        let step = Panel::<4, BYTES>::STRIDE;
                        let offset = Panel::<4, BYTES>::OFFSET;
                        let h = (v + step / 2).div_euclid(step).clamp(-offset, offset - 1);
                        ((v - step * h) * 8) as i8
                    });
                    x[b].scale = w[5 * 4 + b].scale;
                }
            }
            let p = Panel::<4, BYTES>::pack(&w).unwrap();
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
