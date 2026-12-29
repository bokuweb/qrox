//! Compare both paths on one up and one down Expert (raw GGUF ranges).
use qrox::{
    mxfp4::{dot, reference},
    q8::Block,
};
use std::{hint::black_box, time::Instant};
fn main() {
    let mut args = std::env::args().skip(1);
    println!(
        "dotprod={} avx2={}",
        cfg!(target_feature = "dotprod"),
        cfg!(target_feature = "avx2")
    );
    for (name, width, rows) in [("up", 768, 4096), ("down", 4096, 768)] {
        let data = std::fs::read(args.next().expect("pass raw up and down ranges")).unwrap();
        let stride = width / 32 * 17;
        assert_eq!(data.len(), stride * rows);
        let x: Vec<_> = (0..width / 32)
            .map(|i| Block {
                scale: (0x2000u16 + i as u16).to_le_bytes(),
                values: std::array::from_fn(|j| ((i * 31 + j * 177) % 256) as i8),
            })
            .collect();
        let mut out = vec![0.; rows];
        let mut expected = vec![0.; rows];
        let mut times = [vec![], vec![]];
        for round in 0..13 {
            for k in [round % 2, 1 - round % 2] {
                let start = Instant::now();
                let y = if k == 0 { &mut expected } else { &mut out };
                for (row, v) in data.chunks_exact(stride).zip(y.iter_mut()) {
                    *v = if k == 0 {
                        reference(row, &x)
                    } else {
                        dot(row, &x)
                    };
                }
                black_box(&y);
                let us = start.elapsed().as_micros();
                if round > 1 {
                    times[k].push(us)
                }
            }
            assert!(expected
                .iter()
                .zip(&out)
                .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()));
        }
        for t in &mut times {
            t.sort_unstable()
        }
        println!(
            "{name} rows={rows} scalar_us={} optimized_us={} max_abs_err=0",
            times[0][5], times[1][5]
        );
    }
}
