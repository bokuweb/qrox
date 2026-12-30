//! Nano GDP: one generated token, three updates, 128 floats per row.
use core::arch::x86_64::*;

#[inline(always)]
unsafe fn dot(x: &[__m512; 8], k: &[__m512; 8]) -> f32 {
    // Preserve ggml's four accumulators and its AVX-512 reduction tree.
    let pair = |i: usize| {
        _mm512_fmadd_ps(
            x[i + 4],
            k[i + 4],
            _mm512_fmadd_ps(x[i], k[i], _mm512_setzero_ps()),
        )
    };
    _mm512_reduce_add_ps(_mm512_add_ps(
        _mm512_add_ps(pair(0), pair(2)),
        _mm512_add_ps(pair(1), pair(3)),
    ))
}

#[inline(always)]
unsafe fn load(p: *const f32) -> [__m512; 8] {
    core::array::from_fn(|i| _mm512_loadu_ps(p.add(16 * i)))
}

/// # Safety
/// Input and output states are distinct 128x128 matrices. Only the first
/// 64 rows carry data. Keys and values contain three 128-float rows with
/// strides in floats. Query and result span 128 floats, beta spans three.
#[no_mangle]
pub unsafe extern "C" fn qrox_nano_gdp_decode(
    src: *const f32,
    dst: *mut f32,
    k: *const f32,
    ks: usize,
    v: *const f32,
    vs: usize,
    q: *const f32,
    beta: *const f32,
    decay: f32,
    scale: f32,
    result: *mut f32,
) {
    let query = load(q);
    for base in (0..64).step_by(16) {
        for t in 0..3 {
            let key = load(k.add(ks * t));
            let val = v.add(vs * t);
            let b = *beta.add(t);
            let input = if t == 0 { src } else { dst as *const f32 };
            for j in (base..base + 16).step_by(2) {
                let mut a = load(input.add(j * 128));
                let mut c = load(input.add((j + 1) * 128));
                if t == 0 {
                    for i in 0..8 {
                        a[i] = _mm512_mul_ps(a[i], _mm512_set1_ps(decay));
                        c[i] = _mm512_mul_ps(c[i], _mm512_set1_ps(decay));
                    }
                }
                let da = _mm512_set1_ps((*val.add(j) - dot(&a, &key)) * b);
                let dc = _mm512_set1_ps((*val.add(j + 1) - dot(&c, &key)) * b);
                for i in 0..8 {
                    a[i] = _mm512_fmadd_ps(key[i], da, a[i]);
                    c[i] = _mm512_fmadd_ps(key[i], dc, c[i]);
                    _mm512_storeu_ps(dst.add(j * 128 + 16 * i), a[i]);
                    _mm512_storeu_ps(dst.add((j + 1) * 128 + 16 * i), c[i]);
                }
                if t == 2 {
                    *result.add(j) = dot(&a, &query) * scale;
                    *result.add(j + 1) = dot(&c, &query) * scale;
                }
            }
        }
    }
    dst.add(64 * 128).write_bytes(0, 64 * 128);
    result.add(64).write_bytes(0, 64);
}
