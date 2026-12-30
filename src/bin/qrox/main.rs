//! Standalone recurrent block, Q8 projection and routed expert profiler. No ggml runtime or FFI required.
#[cfg(feature = "runtime")]
mod coarse;
mod gdn;
mod gguf;
mod linear;
mod moe;
#[cfg(unix)]
mod nano;
#[cfg(all(
    feature = "runtime",
    target_arch = "x86_64",
    target_feature = "avx512vnni",
    target_feature = "avx512vl",
    target_feature = "f16c",
    target_feature = "fma"
))]
mod panel;
#[cfg(feature = "runtime")]
mod parallel;
mod ple;
mod qsa;
mod shared;
mod silu;
use qrox::q8::{matvec, Block};
use std::{fs::File, hint::black_box, io::BufReader, time::Instant};

fn main() -> std::io::Result<()> {
    let mut args = std::env::args().skip(1);
    #[cfg(unix)]
    if std::env::args().nth(2).as_deref() == Some("--nano-parallel") {
        let file = args.next().unwrap();
        args.next();
        return nano::serve(&file, args.next(), Some(args.collect()));
    }
    let (Some(file), Some(name), expert, None) =
        (args.next(), args.next(), args.next(), args.next())
    else {
        eprintln!("usage: qrox MODEL.gguf --nano-weights or qrox MODEL.gguf --nano-parallel SLOTS [SERVER_ARGS...] or qrox MODEL.gguf --nano-server [1|2|4|8] or qrox SHARD.gguf TENSOR [EXPERT_INDEX] or qrox SHARD.gguf (--moe | --ffn | --gdn | --gdn6 | --linear6 | --qsa6 | --block6 | --qsa-long) (LAYER | all) or qrox SHARD.gguf --stack6 or qrox SHARD.gguf (--forward6 | --generate | --generate6) IDS_FILE");
        std::process::exit(2);
    };
    #[cfg(unix)]
    if name == "--nano-server" {
        return nano::serve(&file, expert, None);
    }
    if matches!(name.as_str(), "--forward6" | "--generate" | "--generate6") {
        let ids = std::fs::read_to_string(expert.ok_or(std::io::ErrorKind::InvalidInput)?)?;
        let second = file
            .strip_suffix("00001-of-00002.gguf")
            .ok_or(std::io::ErrorKind::InvalidInput)?
            .to_owned()
            + "00002-of-00002.gguf";
        let mut r = BufReader::new(File::open(file)?);
        let mut table = BufReader::new(File::open(second)?);
        if name != "--forward6" {
            #[cfg(feature = "runtime")]
            return linear::generate::run(&mut r, &mut table, &ids, name == "--generate6");
            #[cfg(not(feature = "runtime"))]
            return Err(std::io::ErrorKind::Unsupported.into());
        }
        return linear::forward(&mut r, &mut table, &ids);
    }
    if name == "--nano-weights" && expert.is_none() {
        let mut r = BufReader::new(File::open(file)?);
        return gguf::Index::scan(&mut r)?.profile_nano_weights(&mut r, std::io::stdout().lock());
    }
    if name == "--stack6" && expert.is_none() {
        let mut r = BufReader::new(File::open(file)?);
        let idx = gguf::Index::scan(&mut r)?;
        return linear::stack(&mut r, &idx);
    }
    if matches!(
        name.as_str(),
        "--gdn" | "--gdn6" | "--linear6" | "--qsa6" | "--qsa-long" | "--block6" | "--ffn" | "--moe"
    ) {
        let mut r = BufReader::new(File::open(file)?);
        let idx = gguf::Index::scan(&mut r)?;
        let mut run = |layer| match name.as_str() {
            "--qsa-long" => qsa::long(&mut r, &idx, layer),
            "--qsa6" => linear::profile::<qsa::Layer>(&mut r, &idx, layer),
            "--block6" if layer % 4 == 3 => linear::profile::<qsa::Layer>(&mut r, &idx, layer),
            "--block6" | "--linear6" => linear::profile::<gdn::Layer>(&mut r, &idx, layer),
            "--gdn6" => gdn::profile6(&mut r, &idx, layer),
            "--gdn" => gdn::profile(&mut r, &idx, layer),
            _ => moe::profile(&mut r, &idx, layer, name == "--ffn").map(|_| ()),
        };
        if expert.as_deref() == Some("all") {
            for layer in 0..40 {
                if match name.as_str() {
                    "--ffn" | "--moe" | "--block6" => true,
                    "--qsa6" | "--qsa-long" => layer % 4 == 3,
                    _ => layer % 4 != 3,
                } {
                    run(layer)?;
                }
            }
            return Ok(());
        }
        return run(expert
            .and_then(|v| v.parse().ok())
            .ok_or(std::io::ErrorKind::InvalidInput)?);
    }
    let start = Instant::now();
    if let Some(index) = expert {
        let index = index
            .parse()
            .map_err(|_| std::io::ErrorKind::InvalidInput)?;
        let (width, rows, w) = gguf::expert(&mut BufReader::new(File::open(file)?), &name, index)?;
        let load = start.elapsed();
        let mut seed = 1u32;
        let x: Vec<_> = (0..width / 256)
            .map(|_| {
                qrox::q6::Input::new(
                    0.002,
                    std::array::from_fn(|_| {
                        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                        (seed >> 24) as i8
                    }),
                )
            })
            .collect();
        let mut y = vec![0.; rows];
        let mut reference = y.clone();
        assert!(qrox::q6::matvec::<true>(&w, &x, &mut reference));
        let mut times = Vec::new();
        for i in 0..23 {
            let start = Instant::now();
            assert!(qrox::q6::matvec::<false>(
                black_box(&w),
                black_box(&x),
                black_box(&mut y)
            ));
            if i >= 2 {
                times.push(start.elapsed())
            }
        }
        assert!(y == reference && y.iter().all(|v| v.is_finite()));
        times.sort_unstable();
        println!("{name} expert={index} {width}x{rows} bytes={} load_ms={:.3} median_us={:.2} scalar_match=true",w.len(),load.as_secs_f64()*1e3,times[10].as_secs_f64()*1e6);
        return Ok(());
    }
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
