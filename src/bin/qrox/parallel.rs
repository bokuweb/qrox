//! Split complete Q8 rows only inside the decoder's private worker pool.
use qrox::q8::{self, Block};
use rayon::prelude::*;
pub fn active() -> bool {
    rayon::current_thread_index().is_some() && rayon::current_num_threads() > 1
}
fn split<T: Send, U: Sync>(
    w: &[Block],
    x: &[U],
    out: &mut [T],
    width: usize,
    kernel: fn(&[Block], &[U], &mut [T]) -> bool,
) -> bool {
    if w.len() < 32768 || !active() {
        return kernel(w, x, out);
    }
    if width.checked_mul(out.len()) != Some(w.len()) {
        return false;
    }
    let chunk = out
        .len()
        .div_ceil(rayon::current_num_threads() * 2)
        .next_multiple_of(8);
    out.par_chunks_mut(chunk).enumerate().all(|(i, dst)| {
        let start = i * chunk * width;
        kernel(&w[start..start + dst.len() * width], x, dst)
    })
}
pub fn matvec(w: &[Block], x: &[Block], out: &mut [f32]) -> bool {
    split(w, x, out, x.len(), q8::matvec)
}
thread_local! {
    pub static PACK_MIN_ROWS: std::cell::Cell<usize> = const { std::cell::Cell::new(usize::MAX) };
}
pub fn matvec6(w: &[Block], x: &[Block], out: &mut [[f32; 6]]) -> bool {
    #[cfg(any(
        all(target_arch = "aarch64", target_feature = "dotprod"),
        all(
            target_arch = "x86_64",
            target_feature = "avx512vnni",
            target_feature = "avx512vl",
            target_feature = "f16c",
            target_feature = "fma"
        )
    ))]
    if out.len() >= PACK_MIN_ROWS.get() && x.len().is_multiple_of(6) && !x.is_empty() {
        let p: Vec<_> = q8::packed::pack(x).collect();
        return split(w, &p, out, p.len(), q8::packed::apply);
    }
    split(w, x, out, x.len() / 6, q8::matvec6)
}

#[test]
fn ragged_chunks_match_serial() {
    let rows = 515;
    let w = (0..rows * 64)
        .map(|i| Block {
            scale: [0, 60],
            values: [(i % 101) as i8; 32],
        })
        .collect::<Vec<_>>();
    let x = &w[..384];
    let mut single = vec![0.; rows];
    let mut six = vec![[0.; 6]; rows];
    assert!(q8::matvec(&w, &x[..64], &mut single));
    assert!(q8::matvec6(&w, x, &mut six));
    rayon::ThreadPoolBuilder::new()
        .num_threads(3)
        .build()
        .unwrap()
        .install(|| {
            let mut a = vec![0.; rows];
            let mut b = vec![[0.; 6]; rows];
            assert!(matvec(&w, &x[..64], &mut a));
            PACK_MIN_ROWS.set(0);
            assert!(matvec6(&w, x, &mut b));
            assert_eq!(single, a);
            assert_eq!(six, b);
            assert!(!matvec6(&w[1..], x, &mut b));
        });
}

#[cfg(any(
    all(target_arch = "aarch64", target_feature = "dotprod"),
    all(
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512vl",
        target_feature = "f16c",
        target_feature = "fma"
    )
))]
#[test]
#[ignore = "synthetic Q8 six-column throughput, run in release mode"]
fn profile_pack_q8() {
    use std::{hint::black_box, time::Instant};
    for (n, m) in [
        (64, 12288),
        (256, 260),
        (128, 2048),
        (8, 8192),
        (16, 2048),
        (64, 515),
    ] {
        let w = (0..n * m)
            .map(|i| q8::Block {
                scale: (0x1800 + (i % 4096) as u16).to_le_bytes(),
                values: std::array::from_fn(|j| (i * 31 + j * 13) as i8),
            })
            .collect::<Vec<_>>();
        let x = &w[..6 * n];
        let mut a = vec![[0.; 6]; m];
        let mut b = a.clone();
        let mut ts = [vec![], vec![]];
        for i in 0..23 {
            for j in [i % 2, 1 - i % 2] {
                let now = Instant::now();
                if j == 0 {
                    assert!(q8::matvec6(black_box(&w), x, &mut a))
                } else {
                    assert!(q8::packed::apply(
                        black_box(&w),
                        &q8::packed::pack(x).collect::<Vec<_>>(),
                        &mut b
                    ))
                }
                if i >= 2 {
                    ts[j].push(now.elapsed().as_nanos());
                }
            }
            assert_eq!(a, b);
        }
        for t in &mut ts {
            t.sort()
        }
        println!(
            "{}x{} direct_ns={} packed_ns={} speedup={:.3}",
            n * 32,
            m,
            ts[0][10],
            ts[1][10],
            ts[0][10] as f64 / ts[1][10] as f64
        )
    }
}
