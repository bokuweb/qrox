//! Qwen4 shared expert, evaluated on the same normalized input as the router.
use super::gguf::Index;
use qrox::q8::{matvec, Block};
use std::io::{self, Read, Seek};

// Nonnegative FP32 to FP16, round-to-nearest-even, including subnormals.
pub(super) fn scale_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    if bits >= 0x47800000 {
        return 0x7c00;
    }
    if bits < 0x38800000 {
        return (x * 16777216.).round_ties_even() as u16;
    }
    ((bits - 0x38000000 + 0xfff + ((bits >> 13) & 1)) >> 13) as u16
}
#[cfg(feature = "runtime")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SharedRows {
    Off,
    Parallel,
    Local,
}

thread_local! {
    #[cfg(feature="runtime")]
    pub(crate) static SHARED_ROWS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    pub(crate) static Q8_DIRECT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    pub(crate) static Q8_EVEN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    pub(crate) static Q8_BIAS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    pub(crate) static SIMD_QUANT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

// Ignore NaNs like f32::max. Only absolute magnitudes are reduced here;
// Q8_K resolves the sign of the first peak separately.
#[inline(always)]
pub(crate) fn peak<const N: usize>(x: &[f32; N]) -> f32 {
    let (chunks, tail) = x.as_chunks::<16>();
    assert!(tail.is_empty());
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    unsafe {
        use core::arch::x86_64::*;
        let mut v = _mm512_setzero_ps();
        for a in chunks {
            v = _mm512_max_ps(_mm512_abs_ps(_mm512_loadu_ps(a.as_ptr())), v);
        }
        return _mm512_reduce_max_ps(v);
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use core::arch::aarch64::*;
        let mut v = [vdupq_n_f32(0.); 4];
        for a in chunks {
            for j in 0..4 {
                v[j] = vmaxnmq_f32(v[j], vabsq_f32(vld1q_f32(a.as_ptr().add(j * 4))));
            }
        }
        return vmaxnmvq_f32(vmaxnmq_f32(
            vmaxnmq_f32(v[0], v[1]),
            vmaxnmq_f32(v[2], v[3]),
        ));
    }
    #[cfg(not(any(
        target_arch = "aarch64",
        all(target_arch = "x86_64", target_feature = "avx512f")
    )))]
    chunks.iter().flatten().fold(0f32, |a, v| a.max(v.abs()))
}

pub fn quant(x: &[f32; 32]) -> Block {
    if Q8_EVEN.get() {
        return if Q8_DIRECT.get() { native_even::<true>(x) } else { even_block(x) };
    }
    if SIMD_QUANT.get() {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
        if Q8_BIAS.get() {
            return fast_quant_impl::<true>(x);
        }
        fast_quant(x)
    } else {
        scalar_quant(x)
    }
}
fn fast_quant(x: &[f32; 32]) -> Block {
    fast_quant_impl::<false>(x)
}
fn fast_quant_impl<const BIAS: bool>(x: &[f32; 32]) -> Block {
    let d = peak(x) / 127.;
    let inv = if d == 0. { 0. } else { d.recip() };
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    let values = unsafe {
        use core::arch::x86_64::*;
        if !inv.is_finite() {
            return scalar_quant(x);
        }
        let mut q = [0i8; 32];
        for j in [0, 16] {
            let v = _mm512_mul_ps(_mm512_loadu_ps(x.as_ptr().add(j)), _mm512_set1_ps(inv));
            if BIAS {
                // At 0.5, adding its predecessor lands exactly halfway
                // below 1.0 and rounds to 1.0. Two predecessors sum to
                // the float below 1.0. Higher half-integers have wider
                // spacing. Preserve the sign before truncation.
                let sign = _mm512_and_si512(_mm512_castps_si512(v), _mm512_set1_epi32(i32::MIN));
                let bump = _mm512_castsi512_ps(_mm512_or_si512(sign, _mm512_set1_epi32(0x3eff_ffff)));
                let shifted = _mm512_add_round_ps::<{_MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC}>(v, bump);
                let rounded = _mm512_cvttps_epi32(shifted);
                _mm_storeu_si128(q.as_mut_ptr().add(j).cast(), _mm512_cvtepi32_epi8(rounded));
                continue;
            }
            // Signed remainders give both rounding directions directly.
            // Adding 0.5 before conversion would misround its predecessor.
            let base = _mm512_cvttps_epi32(v);
            let rem = _mm512_sub_ps(v, _mm512_cvtepi32_ps(base));
            let up = _mm512_cmp_ps_mask::<_CMP_GE_OQ>(rem, _mm512_set1_ps(0.5));
            let down = _mm512_cmp_ps_mask::<_CMP_LE_OQ>(rem, _mm512_set1_ps(-0.5));
            let inc = _mm512_mask_add_epi32(base, up, base, _mm512_set1_epi32(1));
            let rounded = _mm512_mask_sub_epi32(inc, down, inc, _mm512_set1_epi32(1));
            // Values fit in i8. NaN gives INT_MIN with both masks clear,
            // so truncating to the low byte yields Rust's NaN cast (zero).
            _mm_storeu_si128(q.as_mut_ptr().add(j).cast(), _mm512_cvtepi32_epi8(rounded));
        }
        q
    };
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f")))]
    let values = x.map(|v| (v * inv).round() as i8);
    Block {
        scale: scale_bits(d).to_le_bytes(),
        values,
    }
}

fn scalar_quant(x: &[f32; 32]) -> Block {
    let d = x.iter().fold(0f32, |v, t| v.max(t.abs())) / 127.;
    let inv = if d == 0. { 0. } else { d.recip() };
    Block {
        scale: scale_bits(d).to_le_bytes(),
        values: x.map(|v| (v * inv).round() as i8),
    }
}
pub struct Shared {
    #[cfg(all(
        feature = "runtime",
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512vl",
        target_feature = "f16c",
        target_feature = "fma"
    ))]
    panels: (super::panel::Projection<64>, super::panel::Projection<16>),
    gate: crate::gguf::Blocks,
    up: crate::gguf::Blocks,
    down: crate::gguf::Blocks,
    router: Vec<f32>,
}
impl Shared {
    #[cfg(all(
        feature = "runtime",
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512vl",
        target_feature = "f16c",
        target_feature = "fma"
    ))]
    pub(super) fn configure_panels(&mut self, enabled: bool, release: bool) -> (usize, usize) {
        let bytes = self.panels.0.configure_pair(enabled, &self.gate, &self.up)
            + self.panels.1.configure(enabled, &self.down);
        let mut released = 0;
        if enabled && release {
            for w in [&mut self.gate, &mut self.up, &mut self.down] {
                released += std::mem::size_of_val(&w[..]);
                *w = Default::default();
            }
        }
        (bytes, released)
    }
    pub(super) fn packed(&self) -> bool {
        #[cfg(all(
            feature = "runtime",
            target_arch = "x86_64",
            target_feature = "avx512vnni",
            target_feature = "avx512vl",
            target_feature = "f16c",
            target_feature = "fma"
        ))]
        {
            return self.panels.0.enabled;
        }
        #[allow(unreachable_code)]
        false
    }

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
            #[cfg(all(
                feature = "runtime",
                target_arch = "x86_64",
                target_feature = "avx512vnni",
                target_feature = "avx512vl",
                target_feature = "f16c",
                target_feature = "fma"
            ))]
            panels: Default::default(),
            gate: read("gate", 2048, 512)?,
            up: read("up", 2048, 512)?,
            down: read("down", 512, 2048)?,
        })
    }
    #[cfg(feature = "runtime")]
    pub fn project6(&self, x: [&[f32; 2048]; 6]) -> Vec<[f32; 6]> {
        self.project(x, crate::parallel::matvec6, SharedRows::Off)
    }

    #[cfg(feature = "runtime")]
    pub fn tail(&self, x: &[&[f32; 2048]]) -> Option<Vec<[f32; 2048]>> {
        self.tail_rows(x, SharedRows::Off)
    }

    #[cfg(feature = "runtime")]
    pub(super) fn live_columns<const N: usize>(
        &self,
        x: [&[f32; 2048]; N],
        fuse: SharedRows,
    ) -> Vec<[f32; N]> {
        // Row fusion reads raw weights, which may already have been released.
        let fuse = if self.packed() { SharedRows::Off } else { fuse };
        self.project(x, crate::parallel::matvec_tail, fuse)
    }

    #[cfg(feature = "runtime")]
    pub fn tail_rows(&self, x: &[&[f32; 2048]], fuse: SharedRows) -> Option<Vec<[f32; 2048]>> {
        fn batch<const N: usize>(s: &Shared, x: &[&[f32; 2048]], fuse: SharedRows) -> Vec<[f32; 2048]> {
            let y = s.live_columns::<N>(x.try_into().unwrap(), fuse);
            (0..N).map(|i| std::array::from_fn(|j| y[j][i])).collect()
        }
        Some(match x.len() {
            2 => batch::<2>(self, x, fuse),
            3 => batch::<3>(self, x, fuse),
            4 => batch::<4>(self, x, fuse),
            5 => batch::<5>(self, x, fuse),
            _ => return None,
        })
    }

    #[cfg(feature = "runtime")]
    fn project<const N: usize>(
        &self,
        x: [&[f32; 2048]; N],
        kernel: impl Fn(&[Block], &[Block], &mut [[f32; N]]) -> bool + Sync,
        fuse: SharedRows,
    ) -> Vec<[f32; N]> {
        let p = x.map(|x| {
            let z = self.router.iter().zip(x).map(|(w, x)| w * x).sum::<f32>();
            1. / (1. + (-z).exp())
        });
        let input = x
            .iter()
            .flat_map(|row| row.as_chunks::<32>().0.iter().map(quant))
            .collect::<Vec<_>>();
        let h = if fuse != SharedRows::Off {
            self.hidden_rows::<N>(&input, fuse)
        } else {
            let mut ab = [[0.; N]; 1024];
            if self.packed() {
                #[cfg(all(
                    feature = "runtime",
                    target_arch = "x86_64",
                    target_feature = "avx512vnni",
                    target_feature = "avx512vl",
                    target_feature = "f16c",
                    target_feature = "fma"
                ))]
                self.panels.0.project_shared(&input, &mut ab);
            } else {
                let (a, b) = ab.split_at_mut(512);
                rayon::join(
                    || assert!(kernel(&self.gate, &input, a)),
                    || assert!(kernel(&self.up, &input, b)),
                );
            }
            let (a, b) = ab.split_at(512);
            let mut h = Vec::with_capacity(N * 16);
            for i in 0..N {
                let y: [f32; 512] = std::array::from_fn(|j| {
                    let g = a[j][i];
                    g / (1. + (-g).exp()) * b[j][i]
                });
                h.extend(y.as_chunks::<32>().0.iter().map(quant));
            }
            h
        };
        let mut y = vec![[0.; N]; 2048];
        if self.packed() {
            #[cfg(all(
                feature = "runtime",
                target_arch = "x86_64",
                target_feature = "avx512vnni",
                target_feature = "avx512vl",
                target_feature = "f16c",
                target_feature = "fma"
            ))]
            self.panels.1.project_shared(&h, &mut y);
        } else {
            if fuse == SharedRows::Local {
                assert!(qrox::q8::matvec_columns(&self.down, &h, &mut y));
            } else {
                assert!(kernel(&self.down, &h, &mut y));
            }
        }
        for row in &mut y {
            for i in 0..N {
                row[i] *= p[i];
            }
        }
        y
    }
    // Each job owns one full Q8_0 activation block per position.
    // Keep gate and up local until the block has been requantized.
    #[cfg(feature = "runtime")]
    fn hidden_rows<const N: usize>(&self, input: &[Block], fuse: SharedRows) -> Vec<Block> {
        use rayon::prelude::*;
        let mut tiles = [[input[0]; N]; 16];
        let project = |(t, dst): (usize, &mut [Block; N])| {
            let range = t * 32 * 64..(t + 1) * 32 * 64;
            let mut gate = [[0.; N]; 32];
            let mut up = [[0.; N]; 32];
            assert!(qrox::q8::matvec_columns(&self.gate[range.clone()], input, &mut gate));
            assert!(qrox::q8::matvec_columns(&self.up[range], input, &mut up));
            for (i, block) in dst.iter_mut().enumerate() {
                *block = quant(&std::array::from_fn(|j| {
                    let g = gate[j][i];
                    g / (1. + (-g).exp()) * up[j][i]
                }));
            }
        };
        if fuse == SharedRows::Local {
            tiles.iter_mut().enumerate().for_each(project);
        } else {
            tiles.par_iter_mut().enumerate().for_each(project);
        }
        (0..N).flat_map(|i| tiles.iter().map(move |tile| tile[i])).collect()
    }

    #[cfg(feature = "runtime")]
    fn add_rows(&self, input: &[Block; 64], p: f32, out: &mut [f32; 2048]) {
        use rayon::prelude::*;
        // Each worker produces two complete Q8_0 blocks. No synchronization
        // between gate and up, and no change to the order of a row's sum.
        let kernel = crate::parallel::single_kernel();
        let mut h = [input[0]; 16];
        h.par_chunks_exact_mut(2).enumerate().for_each(|(i, dst)| {
            let range = i * 64 * 64..(i + 1) * 64 * 64;
            let mut a = [0.; 64];
            let mut b = [0.; 64];
            assert!(kernel(&self.gate[range.clone()], input, &mut a));
            assert!(kernel(&self.up[range], input, &mut b));
            for (g, u) in a.iter_mut().zip(b.iter().copied()) {
                *g = *g / (1. + (-*g).exp()) * u;
            }
            for (d, v) in dst.iter_mut().zip(a.as_chunks::<32>().0) {
                *d = quant(v);
            }
        });
        out.par_chunks_exact_mut(128)
            .enumerate()
            .for_each(|(i, dst)| {
                let mut y = [0.; 128];
                assert!(kernel(
                    &self.down[i * 128 * 16..(i + 1) * 128 * 16],
                    &h,
                    &mut y
                ));
                for (o, v) in dst.iter_mut().zip(y) {
                    *o += p * v;
                }
            });
    }
    #[cfg(feature = "runtime")]
    pub(super) fn draft_expert(&self, x: &[f32; 2048]) -> ([&[Block]; 3], f32) {
        assert!(!self.packed());
        let p = self.router.iter().zip(x).map(|(w, x)| w * x).sum::<f32>();
        ([&self.gate, &self.up, &self.down], 1. / (1. + (-p).exp()))
    }

    pub fn add(&self, x: &[f32; 2048], out: &mut [f32; 2048]) {
        let p = self.router.iter().zip(x).map(|(w, x)| w * x).sum::<f32>();
        let p = 1. / (1. + (-p).exp());
        let input: [Block; 64] = std::array::from_fn(|i| quant(&x.as_chunks::<32>().0[i]));
        #[cfg(feature = "runtime")]
        if !self.packed() && SHARED_ROWS.get() && crate::parallel::active() {
            return self.add_rows(&input, p, out);
        }
        let mut ab = [0.; 1024];
        let mut y = [0.; 2048];
        if self.packed() {
            #[cfg(all(
                feature = "runtime",
                target_arch = "x86_64",
                target_feature = "avx512vnni",
                target_feature = "avx512vl",
                target_feature = "f16c",
                target_feature = "fma"
            ))]
            self.panels.0.project(&input, &mut ab);
        } else {
            let (a, b) = ab.split_at_mut(512);
            assert!(matvec(&self.gate, &input, a));
            assert!(matvec(&self.up, &input, b));
        }
        let (a, b) = ab.split_at_mut(512);
        for (g, u) in a.iter_mut().zip(b.iter().copied()) {
            *g = *g / (1. + (-*g).exp()) * u;
        }
        let h: [Block; 16] = std::array::from_fn(|i| quant(&a.as_chunks::<32>().0[i]));
        if self.packed() {
            #[cfg(all(
                feature = "runtime",
                target_arch = "x86_64",
                target_feature = "avx512vnni",
                target_feature = "avx512vl",
                target_feature = "f16c",
                target_feature = "fma"
            ))]
            self.panels.1.project(&h, &mut y);
        } else {
            assert!(matvec(&self.down, &h, &mut y));
        }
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

#[cfg(all(test, feature = "runtime"))]
pub(super) fn synthetic_shared() -> Shared {
    let weights = |seed: usize| {
        (0..512 * 64)
            .map(|i| Block {
                scale: 0x2000u16.to_le_bytes(),
                values: std::array::from_fn(|j| ((i * 13 + j * seed) % 63) as i8 - 31),
            })
            .collect()
    };
    Shared {
        #[cfg(all(
            feature = "runtime",
            target_arch = "x86_64",
            target_feature = "avx512vnni",
            target_feature = "avx512vl",
            target_feature = "f16c",
            target_feature = "fma"
        ))]
        panels: Default::default(),
        gate: weights(1),
        up: weights(11),
        down: weights(5),
        router: (0..2048).map(|i| (i % 7) as f32 * 0.005).collect(),
    }
}
#[cfg(all(
    test,
    feature = "runtime",
    target_arch = "x86_64",
    target_feature = "avx512vnni",
    target_feature = "avx512vl",
    target_feature = "f16c",
    target_feature = "fma"
))]
#[test]
fn shared_short_panels_after_release() {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .stack_size(8 << 20)
        .build()
        .unwrap();
    pool.install(|| {
        let mut w = synthetic_shared();
        let xs: [_; 5] = std::array::from_fn(super::gdn::sample);
        let project = |w: &Shared, n| w.tail(&xs.each_ref()[..n]).unwrap();
        let reference: Vec<_> = (2..=5).map(|n| project(&w, n)).collect();
        let (_, released) = w.configure_panels(true, true);
        assert_eq!(released, 3 * 512 * 64 * 34);
        for (n, expected) in (2..=5).zip(reference) {
            let actual = project(&w, n);
            assert_eq!(actual.len(), n);
            for (a, b) in actual.iter().flatten().zip(expected.iter().flatten()) {
                assert!(a.is_finite());
                assert_eq!(a.to_bits(), b.to_bits(), "width {n}");
            }
        }
    });
}

#[cfg(all(test, feature = "runtime"))]
#[test]
fn batched_shared_expert_matches_six_independent_projections() {
    let shared = synthetic_shared();
    let xs: [_; 6] = std::array::from_fn(super::gdn::sample);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    let got = pool.install(|| shared.project6(xs.each_ref()));
    pool.install(|| {
        for n in 2..=5 {
            let refs = xs.each_ref();
            let baseline = shared.tail(&refs[..n]).unwrap();
            for mode in [SharedRows::Parallel, SharedRows::Local] {
                let fused = shared.tail_rows(&refs[..n], mode).unwrap();
                for (a, b) in baseline.iter().flatten().zip(fused.iter().flatten()) {
                    assert_eq!(a.to_bits(), b.to_bits());
                }
            }
        }
    });
    assert_eq!(got.len(), 2048);
    for (i, x) in xs.iter().enumerate() {
        let mut expected = [0.; 2048];
        shared.add(x, &mut expected);
        let mut split = [0.; 2048];
        pool.install(|| {
            let old = SHARED_ROWS.replace(true);
            shared.add(x, &mut split);
            SHARED_ROWS.set(old);
        });
        assert_eq!(expected, split);
        for (row, want) in got.iter().zip(expected) {
            assert_eq!(row[i], want);
        }
    }
}

#[test]
fn q8_even_native_ties() {
    let mut x = [127.; 32];
    x[..6].copy_from_slice(&[-2.5, -1.5, -0.5, 0.5, 1.5, 2.5]);
    let old = Q8_EVEN.replace(true);
    let q = quant(&x);
    Q8_EVEN.set(old);
    assert_eq!(q.values[..6], [-2, -2, 0, 0, 2, 2]);
}

#[cfg(qrox_blood)]
fn even_block(x: &[f32; 32]) -> Block {
    #[link(name = "qrox_template", kind = "static")]
    unsafe extern "C" {
        fn qrox_quant_even(x: *const f32, n: usize, dst: *mut i8, len: usize) -> f32;
        fn blood_last_trap_code() -> i32;
    }
    let mut values = [0; 32];
    // SAFETY: disjoint, live fixed-size arrays match the Blood slice ABI.
    let d = unsafe {
        let d = qrox_quant_even(x.as_ptr(), 32, values.as_mut_ptr(), 32);
        assert_eq!(blood_last_trap_code(), 0, "Blood Q8 trap");
        d
    };
    Block {
        scale: scale_bits(d).to_le_bytes(),
        values,
    }
}
#[cfg(not(qrox_blood))]
fn even_block(x: &[f32; 32]) -> Block {
    native_even::<false>(x)
}

#[inline]
fn native_even<const DIRECT: bool>(x: &[f32; 32]) -> Block {
    let max = peak(x);
    let d = max / 127.;
    // ggml AVX uses two independent divisions. NEON takes the reciprocal
    // of the rounded scale, which can put a lane on the other side of a tie.
    let inv = if DIRECT {
        if max == 0. { 0. } else { 127. / max }
    } else if d == 0. {
        0.
    } else {
        d.recip()
    };
    // Valid scaled lanes are in [-127, 127]. Preserve scalar saturation
    // for tiny scales whose reciprocal overflows and for non-finite input.
    #[cfg(any(target_arch = "aarch64", all(target_arch = "x86_64", target_feature = "avx512f")))]
    if inv.is_finite() && d.is_finite() {
        let mut values = [0i8; 32];
        // SAFETY: both vectors stay within the 32-lane arrays. Round
        // independently of the caller's floating point rounding mode.
        #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
        unsafe {
            use core::arch::x86_64::*;
            for j in [0, 16] {
                let v = _mm512_mul_ps(_mm512_loadu_ps(x.as_ptr().add(j)), _mm512_set1_ps(inv));
                let q = _mm512_cvt_roundps_epi32::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(v);
                // Narrowing also maps the invalid conversion of NaN to zero.
                _mm_storeu_si128(values.as_mut_ptr().add(j).cast(), _mm512_cvtepi32_epi8(q));
            }
        }
        #[cfg(target_arch = "aarch64")]
        unsafe {
            use core::arch::aarch64::*;
            for j in [0, 8, 16, 24] {
                let a = vmulq_n_f32(vld1q_f32(x.as_ptr().add(j)), inv);
                let b = vmulq_n_f32(vld1q_f32(x.as_ptr().add(j + 4)), inv);
                let pair = vcombine_s16(vmovn_s32(vcvtnq_s32_f32(a)), vmovn_s32(vcvtnq_s32_f32(b)));
                vst1_s8(values.as_mut_ptr().add(j), vmovn_s16(pair));
            }
        }
        return Block { scale: scale_bits(d).to_le_bytes(), values };
    }
    Block {
        scale: scale_bits(d).to_le_bytes(),
        values: x.map(|v| (v * inv).round_ties_even() as i8),
    }
}

// Previous AVX-512 sequence, retained only for same-host comparisons.
#[cfg(all(test, target_arch = "x86_64", target_feature = "avx512f"))]
fn magnitude_quant(x: &[f32; 32]) -> Block {
    let d = peak(x) / 127.;
    let inv = if d == 0. { 0. } else { d.recip() };
    let values = unsafe {
        use core::arch::x86_64::*;
        if !inv.is_finite() {
            return scalar_quant(x);
        }
        let mut q = [0i8; 32];
        for j in [0, 16] {
            let v = _mm512_mul_ps(_mm512_loadu_ps(x.as_ptr().add(j)), _mm512_set1_ps(inv));
            // Fraction relative to the truncated magnitude avoids rounding
            // the float immediately below 0.5 up to 1.0.
            let a = _mm512_abs_ps(v);
            let base = _mm512_cvttps_epi32(a);
            let rem = _mm512_sub_ps(a, _mm512_cvtepi32_ps(base));
            let up = _mm512_cmp_ps_mask::<_CMP_GE_OQ>(rem, _mm512_set1_ps(0.5));
            let mag = _mm512_mask_add_epi32(base, up, base, _mm512_set1_epi32(1));
            let neg = _mm512_cmp_ps_mask::<_CMP_LT_OQ>(v, _mm512_setzero_ps());
            let signed = _mm512_mask_sub_epi32(mag, neg, _mm512_setzero_si512(), mag);
            let valid = _mm512_cmp_ps_mask::<_CMP_ORD_Q>(v, v);
            _mm_storeu_si128(
                q.as_mut_ptr().add(j).cast(),
                _mm512_cvtsepi32_epi8(_mm512_maskz_mov_epi32(valid, signed)),
            );
        }
        q
    };
    Block {
        scale: scale_bits(d).to_le_bytes(),
        values,
    }
}

#[test]
fn biased_rounding_matches_scalar_q8() {
    let check = |x: &[f32; 32]| {
        let reference = scalar_quant(x);
        let got = fast_quant_impl::<true>(x);
        assert_eq!(got.scale, reference.scale);
        assert_eq!(got.values, reference.values, "{x:?}");
    };
    for k in 0..127 {
        let half = (k as f32 + 0.5).to_bits();
        let mut x = [0.; 32];
        for j in 0..15 {
            x[j] = f32::from_bits(half + j as u32 - 7);
            x[j + 16] = -x[j];
        }
        x[15] = 127.;
        x[31] = f32::NAN;
        check(&x);
    }
    for x in [0., -0., f32::INFINITY, f32::NAN, f32::MIN_POSITIVE, f32::MAX] {
        check(&[x; 32]);
    }
    let mut state = 137u32;
    for _ in 0..16384 {
        check(&std::array::from_fn(|_| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            state as i32 as f32 * 1e-9
        }));
    }
}

#[test]
fn signed_remainder_matches_scalar_q8() {
    for k in 0..128 {
        let half = k as f32 + 0.5;
        let mut x = [0.; 32];
        for off in 0..3 {
            let a = f32::from_bits(half.to_bits() + off - 1);
            x[off as usize] = a;
            x[16 + off as usize] = -a;
        }
        x[31] = 127.;
        x[8] = f32::NAN;
        let reference = scalar_quant(&x);
        let got = fast_quant(&x);
        assert_eq!(got.scale, reference.scale);
        assert_eq!(got.values, reference.values);
    }
}

#[test]
fn even_halfway_lanes() {
    let mut x = std::array::from_fn(|i| (i as f32 - 15.5) * 0.25);
    x[31] = -127.0 * 0.25;
    assert_eq!(even_block(&x).values, x.map(|v| (v * 4.).round_ties_even() as i8));
}

#[test]
fn even_direct_matches_avx_scaling() {
    let mut x = [11.; 32];
    x[0] = 5.5 / 127.;
    x[1] = -x[0];
    assert_eq!(&native_even::<false>(&x).values[..2], &[0, 0]);
    let old = (Q8_EVEN.replace(true), Q8_DIRECT.replace(true));
    let q = quant(&x);
    Q8_EVEN.set(old.0);
    Q8_DIRECT.set(old.1);
    assert_eq!(&q.values[..2], &[1, -1]);
    for k in 0..1024 {
        let x = std::array::from_fn(|i| ((i * k) as f32).sin() * k as f32);
        let max = x.iter().fold(0f32, |m, t| m.max(t.abs()));
        let mul = if max == 0. { 0. } else { 127. / max };
        let q = native_even::<true>(&x);
        assert_eq!(q.scale, scale_bits(max / 127.).to_le_bytes());
        assert_eq!(q.values, x.map(|v| (v * mul).round_ties_even() as i8));
    }
}

#[test]
fn even_matches_float_reference() {
    for k in 0..1024 {
        let x = std::array::from_fn(|i| ((i * k) as f32).sin() * k as f32);
        let d = x.iter().fold(0f32, |m, t| m.max(t.abs())) / 127.;
        let inv = if d == 0. { 0. } else { d.recip() };
        let q = even_block(&x);
        assert_eq!(q.scale, scale_bits(d).to_le_bytes());
        assert_eq!(q.values, x.map(|v| (v * inv).round_ties_even() as i8));
    }
}

#[test]
#[ignore = "microbenchmark"]
fn profile_even_block() {
    use std::{hint::black_box, time::Instant};
    let input: Vec<[f32; 32]> = (0..512)
        .map(|k| std::array::from_fn(|i| ((i * 53 + k * 17) as f32).sin()))
        .collect();
    for mode in ["fast", "bias", "magnitude", "scalar_even", "even", "direct", "direct", "even", "scalar_even", "magnitude", "bias", "fast"] {
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f")))]
        if mode == "magnitude" {
            continue;
        }
        let start = Instant::now();
        for _ in 0..2000 {
            for x in &input {
                let x = black_box(x);
                black_box(match mode {
                    "scalar_even" => {
                        let d = peak(x) / 127.;
                        let inv = if d == 0. { 0. } else { d.recip() };
                        Block {
                            scale: scale_bits(d).to_le_bytes(),
                            values: x.map(|v| (v * inv).round_ties_even() as i8),
                        }
                    }
                    "even" => even_block(x),
                    "direct" => native_even::<true>(x),
                    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
                    "magnitude" => magnitude_quant(x),
                    "bias" => fast_quant_impl::<true>(x),
                    _ => fast_quant(x),
                });
            }
        }
        eprintln!(
            "blood={} mode={mode} ns/block={:.2}",
            cfg!(qrox_blood),
            start.elapsed().as_nanos() as f64 / 1_024_000.
        );
    }
}

#[cfg(all(
    feature = "runtime",
    target_arch = "x86_64",
    target_feature = "avx512vnni",
    target_feature = "avx512vl",
    target_feature = "f16c",
    target_feature = "fma"
))]
#[test]
#[ignore]
fn profile_shared_panels() {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .stack_size(8 << 20)
        .build()
        .unwrap();
    let rows = std::env::var_os("QROX_PROFILE_SHARED_ROWS").is_some();
    pool.broadcast(|_| {
        crate::shared::SHARED_ROWS.set(rows);
        crate::parallel::PACK_MIN_ROWS.set(0);
        crate::parallel::vnni::ZMM.set(true);
    });
    pool.install(|| {
        let mut w = synthetic_shared();
        let xs: [_; 6] = std::array::from_fn(super::gdn::sample);
        let run = |w: &Shared, n| {
            let start = std::time::Instant::now();
            let mut y = [0.; 2048];
            if n == 1 {
                w.add(&xs[0], &mut y);
                (start.elapsed().as_nanos(), y.to_vec())
            } else {
                let rows = w.project6(xs.each_ref());
                (start.elapsed().as_nanos(), rows.into_flattened())
            }
        };
        let reference = [run(&w, 1).1, run(&w, 6).1];
        let (bytes, _) = w.configure_panels(true, false);
        for (i, n) in [1, 6].into_iter().enumerate() {
            let mut times = [vec![], vec![]];
            for t in 0..84 {
                for mode in [t % 2, 1 - t % 2] {
                    w.configure_panels(mode == 1, false);
                    let (dt, y) = run(&w, n);
                    assert_eq!(y.len(), reference[i].len());
                    assert!(y
                        .iter()
                        .zip(&reference[i])
                        .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()));
                    if t >= 4 {
                        times[mode].push(dt);
                    }
                }
            }
            let [raw, packed] = times.map(|mut v| {
                v.sort_unstable();
                (v[39] + v[40]) / 2
            });
            eprintln!(
                "shared_panel n={n} bytes={bytes} rows={rows} raw_ns={raw} panel_ns={packed}"
            );
        }
        assert_eq!(w.configure_panels(true, true), (0, 3 * 512 * 64 * 34));
        for (i, n) in [1, 6].into_iter().enumerate() {
            assert_eq!(run(&w, n).1, reference[i]);
        }
        // Simulate non-contiguous live lanes after releasing all raw weights.
        let order = [5, 2, 4, 0, 3];
        let live = order.map(|i| &xs[i]);
        let padded = w.project6(xs.each_ref());
        for n in 2..=5 {
            let check = |out: &[[f32; 2048]]| {
                assert_eq!(out.len(), n);
                for (row, &i) in out.iter().zip(&order) {
                    for (&actual, expected) in row.iter().zip(&padded) {
                        assert!(actual.is_finite());
                        assert_eq!(actual.to_bits(), expected[i].to_bits());
                    }
                }
            };
            for fuse in [SharedRows::Local, SharedRows::Parallel] {
                check(&w.tail_rows(&live[..n], fuse).unwrap());
            }
            let mut times = [Vec::new(), Vec::new()];
            for t in 0..84 {
                for mode in [t % 2, 1 - t % 2] {
                    let start = std::time::Instant::now();
                    if mode == 0 {
                        std::hint::black_box(w.project6(xs.each_ref()));
                    } else {
                        let out = w.tail(&live[..n]).unwrap();
                        let dt = start.elapsed().as_nanos();
                        check(&out);
                        if t >= 4 { times[1].push(dt); }
                        continue;
                    }
                    if t >= 4 { times[0].push(start.elapsed().as_nanos()); }
                }
            }
            let [six, compact] = times.map(|mut v| {
                v.sort_unstable();
                (v[39] + v[40]) / 2
            });
            eprintln!("shared_live n={n} padded_ns={six} compact_ns={compact} ratio={:.3}",
                six as f64 / compact as f64);
        }
    });
}
