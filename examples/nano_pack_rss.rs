//! Synthetic source residency benchmark. Each policy runs in a fresh process.
//! Does not load a model, run inference or measure the OS page cache.
use memmap2::MmapOptions;
use std::{
    fs::OpenOptions,
    hint::black_box,
    io::{self, Write},
    process::{self, Command},
    time::Instant,
};

fn measure(stream: bool) -> io::Result<()> {
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    assert!(page > 0);
    let page = page as usize;
    let path = std::env::temp_dir().join(format!("qrox-pack-{}.tmp", process::id()));
    let mut file = OpenOptions::new()
        .create_new(true)
        .write(true)
        .read(true)
        .open(&path)?;
    std::fs::remove_file(path)?;
    // 16 experts per tensor, 16 tensors, unaligned first byte like GGUF.
    let tensor = 16 * 768 * 4096 / 32 * 17;
    let total = tensor * 16;
    let pattern: Vec<u8> = (0usize..1024 * 1024)
        .map(|i| (i * 71 + i / 97) as u8)
        .collect();
    for _ in 0..total / pattern.len() {
        file.write_all(&pattern)?;
    }
    file.write_all(&pattern[..32])?;
    let mut dst = vec![0u8; total];
    let start = Instant::now();
    let mut opts = MmapOptions::new();
    #[cfg(target_os = "linux")]
    if !stream {
        opts.populate();
    }
    opts.len(total + 32);
    // The temporary file is unlinked and never modified again.
    let src = unsafe { opts.map(&file)? };
    for (i, (input, output)) in src[32..]
        .chunks_exact(tensor)
        .zip(dst.chunks_exact_mut(tensor))
        .enumerate()
    {
        let k = if i % 2 == 0 { 24 } else { 128 };
        assert!(unsafe {
            qrox::mxfp4::qrox_nano_pack(input.as_ptr(), output.as_mut_ptr(), tensor, k)
        });
        if stream {
            let skip = (page - input.as_ptr() as usize % page) % page;
            let len = (tensor - skip) / page * page;
            // As in the GGUF loader, drop only fully consumed file-backed pages.
            let rc = unsafe {
                libc::madvise(
                    input.as_ptr().add(skip).cast_mut().cast(),
                    len,
                    libc::MADV_DONTNEED,
                )
            };
            if rc != 0 {
                return Err(io::Error::last_os_error());
            }
        }
    }
    let elapsed = start.elapsed();
    black_box(&dst);
    let mut usage = unsafe { std::mem::zeroed() };
    if unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut usage) } != 0 {
        return Err(io::Error::last_os_error());
    }
    let unit = if cfg!(target_os = "macos") {
        1048576.
    } else {
        1024.
    };
    let checksum: u64 = dst
        .iter()
        .enumerate()
        .map(|(i, x)| *x as u64 * (i % 257) as u64)
        .sum();
    println!(
        "rss_pack={stream} source_mib={} peak_mib={:.1} load_ms={:.1} checksum={checksum}",
        total >> 20,
        usage.ru_maxrss as f64 / unit,
        elapsed.as_secs_f64() * 1e3
    );
    Ok(())
}
fn main() -> io::Result<()> {
    if let Some(mode) = std::env::args().nth(1) {
        return measure(mode == "stream");
    }
    let mut previous = None;
    for mode in ["regular", "stream"] {
        let result = Command::new(std::env::current_exe()?).arg(mode).output()?;
        if !result.status.success() {
            return Err(io::Error::other(format!(
                "{mode} failed: {} {}",
                result.status,
                String::from_utf8_lossy(&result.stderr)
            )));
        }
        let line = String::from_utf8(result.stdout).unwrap();
        print!("{line}");
        let checksum = line.split_once("checksum=").unwrap().1.to_owned();
        if let Some(old) = previous {
            assert_eq!(checksum, old);
        }
        previous = Some(checksum);
    }
    Ok(())
}
