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
/// Input and output states are 128x128 matrices, either disjoint or identical.
/// Each row is loaded before it is overwritten. Only the first
/// 64 rows carry data. Keys and values contain three 128-float rows with
/// strides in floats. Query and result span 128 floats, beta spans three.
/// Scratch updates leave the unused upper half of the state untouched.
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
    scratch: bool,
) {
    // Family 19h (Zen 4) was profiled separately from 1Ah.
    let kernel = if use_pair() { register_pair } else { staged };
    kernel(
        src, dst, k, ks, v, vs, q, beta, decay, scale, result, scratch,
    );
}

#[inline]
fn use_pair() -> bool {
    crate::mxfp4::raw4_cpu(true) && !crate::mxfp4::raw4_cpu(false)
}

#[inline(never)]
unsafe extern "C" fn staged(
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
    scratch: bool,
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
    if !scratch {
        dst.add(64 * 128).write_bytes(0, 64 * 128);
    }
    result.add(64).write_bytes(0, 64);
}

#[inline(never)]
unsafe extern "C" fn register_pair(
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
    scratch: bool,
) {
    for j in (0..64).step_by(2) {
        let mut a = load(src.add(j * 128));
        let mut c = load(src.add((j + 1) * 128));
        for i in 0..8 {
            a[i] = _mm512_mul_ps(a[i], _mm512_set1_ps(decay));
            c[i] = _mm512_mul_ps(c[i], _mm512_set1_ps(decay));
        }
        for t in 0..3 {
            let key = load(k.add(ks * t));
            let val = v.add(vs * t);
            let b = *beta.add(t);
            let da = _mm512_set1_ps((*val.add(j) - dot(&a, &key)) * b);
            let dc = _mm512_set1_ps((*val.add(j + 1) - dot(&c, &key)) * b);
            for i in 0..8 {
                a[i] = _mm512_fmadd_ps(key[i], da, a[i]);
                c[i] = _mm512_fmadd_ps(key[i], dc, c[i]);
            }
        }
        let query = load(q);
        *result.add(j) = dot(&a, &query) * scale;
        *result.add(j + 1) = dot(&c, &query) * scale;
        for i in 0..8 {
            _mm512_storeu_ps(dst.add(j * 128 + 16 * i), a[i]);
            _mm512_storeu_ps(dst.add((j + 1) * 128 + 16 * i), c[i]);
        }
    }
    if !scratch {
        dst.add(64 * 128).write_bytes(0, 64 * 128);
    }
    result.add(64).write_bytes(0, 64);
}

#[test]
#[ignore = "AMD three-step GDP row pairs"]
fn profile_register_pair() {
    extern crate std;
    use std::{hint::black_box, println, time::Instant, vec, vec::Vec};
    let values = |n: usize| {
        (0..n)
            .map(|i| ((i * 37 + 73) % 307) as f32 / 1536. - 0.1)
            .collect::<Vec<_>>()
    };
    println!("gdp_pair dispatched={}", use_pair());
    let trial = if use_pair() {
        qrox_nano_gdp_decode
    } else {
        register_pair
    };
    for slots in [1, 8] {
        let heads = slots * 8;
        let size = heads * 128 * 128;
        let src = values(size);
        let kv = values(heads * 7 * 128);
        let beta = [0.25, 0.31, 0.45];
        for scratch in [false, true] {
            let mut state = [vec![0.5; size], vec![0.5; size]];
            let mut out = [vec![f32::NAN; heads * 128], vec![f32::NAN; heads * 128]];
            let mut times = [[0u128; 31]; 2];
            for round in 0..35 {
                for step in 0..2 {
                    let mode = (round + step) % 2;
                    let start = Instant::now();
                    for h in 0..heads {
                        unsafe {
                            let input = src.as_ptr().add(h * 128 * 128);
                            let dst = state[mode].as_mut_ptr().add(h * 128 * 128);
                            let k = kv.as_ptr().add(h * 7 * 128);
                            let y = out[mode].as_mut_ptr().add(h * 128);
                            if mode == 0 {
                                staged(
                                    input,
                                    dst,
                                    k,
                                    128,
                                    k.add(384),
                                    128,
                                    k.add(768),
                                    beta.as_ptr(),
                                    0.94,
                                    0.09,
                                    y,
                                    scratch,
                                );
                            } else {
                                trial(
                                    input,
                                    dst,
                                    k,
                                    128,
                                    k.add(384),
                                    128,
                                    k.add(768),
                                    beta.as_ptr(),
                                    0.94,
                                    0.09,
                                    y,
                                    scratch,
                                );
                            }
                        }
                    }
                    black_box((&state[mode], &out[mode]));
                    if round >= 4 {
                        times[mode][round - 4] = start.elapsed().as_nanos();
                    }
                }
                if round == 0 {
                    for pair in [&state, &out] {
                        assert!(pair[0]
                            .iter()
                            .zip(&pair[1])
                            .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()));
                    }
                }
            }
            let [base, trial] = times.map(|mut t| {
                t.sort_unstable();
                t[15] as f64 / 1000.
            });
            println!("gdp_pair slots={slots} scratch={scratch} base_us={base:.3} pair_us={trial:.3} gain={:.3}",base/trial);
        }
    }
}

#[test]
fn padded_strides_and_distinct_updates() {
    extern crate std;
    fn reference_dot(row: &[f32], key: &[f32]) -> f32 {
        let mut acc = [0f32; 64];
        for i in 0..128 {
            acc[i % 64] = row[i].mul_add(key[i], acc[i % 64]);
        }
        for half in [32, 16, 8, 4, 2, 1] {
            for i in 0..half {
                acc[i] += acc[i + half];
            }
        }
        acc[0]
    }
    let values = |n: usize| {
        (0..n)
            .map(|i| ((i * 37 + 73) % 307) as f32 / 1536. - 0.1)
            .collect::<std::vec::Vec<_>>()
    };
    let (ks, vs) = (173, 213);
    let (key, val, query) = (values(3 * ks), values(3 * vs), values(128));
    let mut state = values(128 * 128);
    state[64 * 128..].fill(0.);
    let beta = [0.25, 0.31, 0.45];
    let mut result = [f32::NAN; 128];
    let mut next = std::vec![f32::NAN;128*128];
    unsafe {
        qrox_nano_gdp_decode(
            state.as_ptr(),
            next.as_mut_ptr(),
            key.as_ptr(),
            ks,
            val.as_ptr(),
            vs,
            query.as_ptr(),
            beta.as_ptr(),
            0.94,
            0.09,
            result.as_mut_ptr(),
            false,
        );
    }
    // Subsequent tokens reuse the previous state in place. Scratch mode
    // must leave its unused half untouched, even with nonzero padding.
    for scratch in [false, true] {
        let mut in_place = state.clone();
        in_place[64 * 128..].fill(42.);
        let ptr = in_place.as_mut_ptr();
        let mut scores = [f32::NAN; 128];
        unsafe {
            register_pair(
                ptr,
                ptr,
                key.as_ptr(),
                ks,
                val.as_ptr(),
                vs,
                query.as_ptr(),
                beta.as_ptr(),
                0.94,
                0.09,
                scores.as_mut_ptr(),
                scratch,
            );
        }
        assert_eq!(scores.map(f32::to_bits), result.map(f32::to_bits));
        assert!(in_place[..64 * 128]
            .iter()
            .zip(&next)
            .all(|(a, b)| a.to_bits() == b.to_bits()));
        let pad: f32 = if scratch { 42. } else { 0. };
        assert!(in_place[64 * 128..]
            .iter()
            .all(|x| x.to_bits() == pad.to_bits()));
    }
    for (j, row) in state.chunks_exact_mut(128).take(64).enumerate() {
        for x in row.iter_mut() {
            *x *= 0.94;
        }
        for t in 0..3 {
            let k = &key[t * ks..];
            let d = (val[t * vs + j] - reference_dot(row, k)) * beta[t];
            for i in 0..128 {
                row[i] = k[i].mul_add(d, row[i]);
            }
        }
        assert_eq!(
            result[j].to_bits(),
            (reference_dot(row, &query) * 0.09).to_bits()
        );
    }
    assert!(result[64..].iter().all(|x| x.to_bits() == 0));
    assert!(state
        .iter()
        .zip(next)
        .all(|(x, y)| x.to_bits() == y.to_bits()));
}
