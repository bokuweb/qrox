//! Eight Q8 columns in block-major order. Reuse each conversion across
//! every output row owned by this worker.
use super::*;
use core::arch::x86_64::*;

#[repr(C, align(32))]
struct Inputs {
    values: [[i8; 32]; 8],
    scales: [f32; 8],
}

#[inline(never)]
unsafe fn eight<const R: usize>(w: &[Block], x: &[[Block; 96]; 8], y: *mut f32, stride: usize) {
    let inputs: [Inputs; 96] = core::array::from_fn(|k| Inputs {
        values: core::array::from_fn(|c| x[c][k].values.map(|v| v ^ i8::MIN)),
        scales: core::array::from_fn(|c| x[c][k].factor()),
    });
    for (i, tile) in w.chunks_exact(R * 96).enumerate() {
        let mut sums = [[_mm256_setzero_ps(); 8]; R];
        for (k, a) in inputs.iter().enumerate() {
            let weights: [_; R] = core::array::from_fn(|r| {
                let b = tile.get_unchecked(r * 96 + k);
                let v = _mm256_loadu_si256(b.values.as_ptr().cast());
                (v, b.bias(v), b.factor())
            });
            for c in 0..8 {
                let xv = _mm256_load_si256(a.values[c].as_ptr().cast());
                for r in 0..R {
                    let (v, bias, d) = weights[r];
                    let dot = _mm256_cvtepi32_ps(_mm256_dpbusd_epi32(bias, xv, v));
                    sums[r][c] = _mm256_fmadd_ps(dot, _mm256_set1_ps(d * a.scales[c]), sums[r][c]);
                }
            }
        }
        for (r, row) in sums.into_iter().enumerate() {
            for (c, v) in row.into_iter().enumerate() {
                let a = _mm_add_ps(_mm256_extractf128_ps::<1>(v), _mm256_castps256_ps128(v));
                let b = _mm_add_ps(a, _mm_movehl_ps(a, a));
                y.add(c * stride + i * R + r)
                    .write(_mm_cvtss_f32(_mm_add_ss(b, _mm_movehdup_ps(b))));
            }
        }
    }
}

#[test]
#[ignore = "synthetic Nano dense profile"]
fn profile_eight() {
    extern crate std;
    use std::{hint::black_box, println, time::Instant, vec, vec::Vec};
    let block = |i: usize| Block {
        scale: (0x2000u16 + (i % 4096) as u16).to_le_bytes(),
        values: core::array::from_fn(|j| (i * 37 + j * 13 + i * j) as i8),
    };
    let x = core::array::from_fn(|c| core::array::from_fn(|k| block(91 * c + k)));
    for n in [24, 96, 288, 8192] {
        let w: Vec<_> = (0..n * 96).map(block).collect();
        let mut outputs = core::array::from_fn::<_, 3, _>(|_| vec![f32::NAN; n * 8]);
        let mut times = [Vec::new(), Vec::new(), Vec::new()];
        let reps = (4096 / n).max(1);
        for round in 0..18 {
            for step in 0..3 {
                let j = (round + step) % 3;
                let out = outputs[j].as_mut_ptr();
                let start = Instant::now();
                for _ in 0..reps {
                    unsafe {
                        match j {
                            0 => qrox_nano_project(w.as_ptr(), x.as_ptr().cast(), out, n, 8, n),
                            1 => eight::<1>(&w, &x, out, n),
                            _ => eight::<2>(&w, &x, out, n),
                        }
                    }
                    black_box(&outputs[j]);
                }
                if round >= 3 {
                    times[j].push(start.elapsed().as_nanos() as f64 / (reps * n) as f64);
                }
            }
            for result in &outputs[1..] {
                assert!(result
                    .iter()
                    .zip(&outputs[0])
                    .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()));
            }
        }
        let [old, one, two] = times.map(|mut v| {
            v.sort_by(f64::total_cmp);
            v[7]
        });
        println!("rows={n} ns/row split={old:.1} packed1={one:.1} packed2={two:.1} speedup1={:.3} speedup2={:.3}",old/one,old/two);
    }
}
