//! Standalone Q8 projection profiler. No ggml runtime or FFI required.
mod gguf;
use qrox::q8::{matvec, Block};
use std::{fs::File, hint::black_box, io::BufReader, time::Instant};

fn main() -> std::io::Result<()> {
    let mut args = std::env::args().skip(1);
    let (Some(file), Some(name), None) = (args.next(), args.next(), args.next()) else {
        eprintln!("usage: qrox SHARD.gguf TENSOR");
        std::process::exit(2);
    };
    let start = Instant::now();
    let w = gguf::matrix(&mut BufReader::new(File::open(file)?), &name)?;
    let load = start.elapsed();
    let mut seed = 1u32;
    let x: Vec<_> = (0..w.width / 32)
        .map(|_| Block {
            scale: 0x2000u16.to_le_bytes(),
            values: std::array::from_fn(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed >> 24) as i8
            }),
        })
        .collect();
    let mut y = vec![0.; w.rows];
    let mut times = Vec::new();
    for i in 0..23 {
        let start = Instant::now();
        assert!(matvec(black_box(&w.blocks), black_box(&x), &mut y));
        black_box(&y);
        if i >= 2 {
            times.push(start.elapsed());
        }
    }
    assert!(y.iter().all(|v| v.is_finite()));
    times.sort_unstable();
    println!(
        "{} {}x{} bytes={} load_ms={:.3} median_us={:.2} sum={:.6}",
        name,
        w.width,
        w.rows,
        w.blocks.len() * 34,
        load.as_secs_f64() * 1e3,
        times[10].as_secs_f64() * 1e6,
        y.iter().map(|&v| v as f64).sum::<f64>()
    );
    Ok(())
}
