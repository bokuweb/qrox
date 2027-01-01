//! Optional vector SiLU for the routed gate before Q8_K quantization.
thread_local! {
    pub(crate) static HC: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub(crate) static SIMD: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
}
pub(crate) const AVAILABLE: bool = cfg!(any(
    target_arch = "aarch64",
    all(target_arch = "x86_64", target_feature = "avx512f")
));

fn scalar(gate: &mut [f32], up: &[f32]) {
    for (g, t) in gate.iter_mut().zip(up) {
        *g = *g / (1. + (-*g).exp()) * t;
    }
}

pub(crate) fn apply<const N: usize>(gate: &mut [f32; N], up: &[f32; N]) {
    if AVAILABLE && SIMD.get() {
        #[cfg(any(
            target_arch = "aarch64",
            all(target_arch = "x86_64", target_feature = "avx512f")
        ))]
        {
            for (g, u) in gate.chunks_exact_mut(WIDTH).zip(up.chunks_exact(WIDTH)) {
                // SAFETY: both slices cover a full vector, ISA selected at compile time.
                unsafe { vector::<false>(g, u) };
            }
            let tail = N - N % WIDTH;
            return scalar(&mut gate[tail..], &up[tail..]);
        }
    }
    scalar(gate, up);
}

// For |x| <= 80 the power of two stays normal. Reduce -x = n ln(2) + r,
// |r| <= ln(2)/2, then evaluate exp(r) through degree 7 with fused steps.
// Fall back for an entire vector if any lane is out of range or unordered.
#[cfg(any(
    target_arch = "aarch64",
    all(target_arch = "x86_64", target_feature = "avx512f")
))]
macro_rules! reduced_exp {
    ($x:expr,$n:expr,$fma:ident,$splat:ident) => {{
        let r = $fma($splat(-0.69314575), $n, $x);
        let r = $fma($splat(-1.4286068e-6), $n, r);
        let mut p = $splat(1. / 5040.);
        for c in [1. / 720., 1. / 120., 1. / 24., 1. / 6., 0.5, 1., 1.] {
            p = $fma(p, r, $splat(c));
        }
        p
    }};
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
const WIDTH: usize = 16;
#[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
unsafe fn vector<const SIGMOID: bool>(g: &mut [f32], u: &[f32]) {
    use core::arch::x86_64::*;
    let a = _mm512_loadu_ps(g.as_ptr());
    if _mm512_cmp_ps_mask::<_CMP_LE_OQ>(_mm512_abs_ps(a), _mm512_set1_ps(80.)) != u16::MAX {
        return if SIGMOID {
            sigmoid_scalar(g)
        } else {
            scalar(g, u)
        };
    }
    let x = _mm512_sub_ps(_mm512_setzero_ps(), a);
    let n = _mm512_roundscale_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
        _mm512_mul_ps(x, _mm512_set1_ps(std::f32::consts::LOG2_E)),
    );
    let p = reduced_exp!(x, n, _mm512_fmadd_ps, _mm512_set1_ps);
    let d = _mm512_add_ps(_mm512_set1_ps(1.), _mm512_scalef_ps(p, n));
    if SIGMOID {
        return _mm512_storeu_ps(g.as_mut_ptr(), _mm512_div_ps(_mm512_set1_ps(1.), d));
    }
    _mm512_storeu_ps(
        g.as_mut_ptr(),
        _mm512_mul_ps(_mm512_div_ps(a, d), _mm512_loadu_ps(u.as_ptr())),
    );
}

#[cfg(target_arch = "aarch64")]
const WIDTH: usize = 4;
#[cfg(target_arch = "aarch64")]
unsafe fn vector<const SIGMOID: bool>(g: &mut [f32], u: &[f32]) {
    use core::arch::aarch64::*;
    let a = vld1q_f32(g.as_ptr());
    if vminvq_u32(vcleq_f32(vabsq_f32(a), vdupq_n_f32(80.))) != u32::MAX {
        return if SIGMOID {
            sigmoid_scalar(g)
        } else {
            scalar(g, u)
        };
    }
    let x = vnegq_f32(a);
    let n = vrndnq_f32(vmulq_n_f32(x, std::f32::consts::LOG2_E));
    let madd = |a, b, c| vfmaq_f32(c, a, b);
    let p = reduced_exp!(x, n, madd, vdupq_n_f32);
    let pow = vreinterpretq_f32_s32(vshlq_n_s32::<23>(vaddq_s32(
        vcvtq_s32_f32(n),
        vdupq_n_s32(127),
    )));
    let d = vaddq_f32(vdupq_n_f32(1.), vmulq_f32(p, pow));
    if SIGMOID {
        return vst1q_f32(g.as_mut_ptr(), vdivq_f32(vdupq_n_f32(1.), d));
    }
    vst1q_f32(
        g.as_mut_ptr(),
        vmulq_f32(vdivq_f32(a, d), vld1q_f32(u.as_ptr())),
    );
}

// Separate libm calls from the reciprocal so the latter can vectorize.
fn sigmoid_scalar(x: &mut [f32]) {
    for v in x.iter_mut() {
        *v = (-*v).exp();
    }
    for v in x {
        *v = (1. + *v).recip();
    }
}

#[inline]
pub(crate) fn sigmoid(x: &mut [f32]) {
    #[cfg(any(
        target_arch = "aarch64",
        all(target_arch = "x86_64", target_feature = "avx512f")
    ))]
    if HC.get() {
        let mut chunks = x.chunks_exact_mut(WIDTH);
        for g in &mut chunks {
            // SAFETY: one complete vector. SIGMOID never reads the up projection.
            unsafe { vector::<true>(g, &[]) };
        }
        return sigmoid_scalar(chunks.into_remainder());
    }
    sigmoid_scalar(x);
}

#[test]
fn hc_sigmoid_preserves_scalar_and_bounds_vector_error() {
    let mut values: Vec<_> = (-8192..=8192).map(|i| i as f32 / 100.).collect();
    values.extend([f32::INFINITY, f32::NEG_INFINITY, f32::NAN, -0., 0.]);
    for enabled in [false, true] {
        let old = HC.replace(enabled);
        let mut out = values.clone();
        sigmoid(&mut out);
        HC.set(old);
        for (&x, y) in values.iter().zip(out) {
            let expected = (1. + (-x).exp()).recip();
            if expected.is_nan() {
                assert!(y.is_nan());
            } else if enabled {
                assert!(
                    (y - expected).abs() <= 2. * f32::EPSILON * expected,
                    "{x} {y} {expected}"
                );
            } else {
                assert_eq!(y.to_bits(), expected.to_bits());
            }
        }
    }
}
