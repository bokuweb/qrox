//! Split complete Q8 rows only inside the decoder's private worker pool.
use qrox::q8::{self, Block};
use rayon::prelude::*;
pub fn active() -> bool {
    rayon::current_thread_index().is_some() && rayon::current_num_threads() > 1
}
fn split<T: Send>(
    w: &[Block],
    x: &[Block],
    out: &mut [T],
    width: usize,
    kernel: fn(&[Block], &[Block], &mut [T]) -> bool,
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
pub fn matvec6(w: &[Block], x: &[Block], out: &mut [[f32; 6]]) -> bool {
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
            assert!(matvec6(&w, x, &mut b));
            assert_eq!(single, a);
            assert_eq!(six, b);
            assert!(!matvec6(&w[1..], x, &mut b));
        });
}
