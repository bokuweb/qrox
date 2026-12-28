//! Emit a local Q6_K matrix, two activation blocks and scalar reference outputs.
#[allow(dead_code)]
#[path = "../src/bin/qrox/gguf.rs"]
mod gguf;
use qrox::q6::{matvec, Input};
use std::{
    fs::File,
    hint::black_box,
    io::{BufReader, BufWriter, Write},
    time::Instant,
};
fn main() -> std::io::Result<()> {
    let mut args = std::env::args().skip(1);
    let file = args.next().unwrap();
    let index = args.next().unwrap().parse().unwrap();
    let (width, rows, w) = if file == "--synthetic" {
        let mut seed = (index as u32).wrapping_add(3);
        let mut w = vec![0u8; 4096 * 210];
        for block in w.chunks_exact_mut(210) {
            for v in &mut block[..208] {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                *v = (seed >> 24) as u8;
            }
            block[208..].copy_from_slice(&0x1800u16.to_le_bytes());
        }
        (512, 2048, w)
    } else {
        let mut reader = BufReader::new(File::open(file)?);
        gguf::expert(&mut reader, "blk.32.ffn_down_exps.weight", index)?
    };
    assert_eq!((width, rows), (512, 2048));
    let mut seed = 1u32;
    let x: [Input; 2] = std::array::from_fn(|_| {
        Input::new(
            0.002,
            std::array::from_fn(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed >> 24) as i8
            }),
        )
    });
    let mut reference = vec![0.; rows];
    assert!(matvec::<true>(&w, &x, &mut reference));
    let mut out = BufWriter::new(File::create("build/q6.bin")?);
    out.write_all(&w)?;
    for a in &x {
        out.write_all(&a.q.map(|v| v as u8))?;
    }
    for v in &reference {
        out.write_all(&v.to_le_bytes())?;
    }
    out.flush()?;
    let mut y = vec![0.; rows];
    let mut times = Vec::new();
    for i in 0..23 {
        let start = Instant::now();
        assert!(matvec::<false>(
            black_box(&w),
            black_box(&x),
            black_box(&mut y)
        ));
        let ns = start.elapsed().as_nanos();
        assert_eq!(reference, y);
        if i >= 2 {
            times.push(ns);
        }
    }
    times.sort_unstable();
    println!("expert={index} rust_ns={}", times[10]);
    Ok(())
}
