//! CPU compatibility path. Keep Nano's graph and embedded Jinja in llama-server.
use std::{
    fs::File,
    io::{self, BufReader},
    os::unix::process::CommandExt,
    process::Command,
};

pub fn serve(file: &str, slots: Option<String>) -> io::Result<()> {
    let n = match slots.as_deref().unwrap_or("1") {
        "1" => 1,
        "2" => 2,
        "4" => 4,
        "8" => 8,
        _ => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "expected 1, 2, 4 or 8 slots",
            ))
        }
    };
    let mut reader = BufReader::with_capacity(256 * 1024, File::open(file)?);
    let len = reader.get_ref().metadata()?.len();
    let index = super::gguf::Index::scan(&mut reader)?;
    let layers = index.nano_layers(len)?;
    eprintln!("Nano MXFP4: {layers} routed layers, {n} CPU slots");
    let server = std::env::var_os("QROX_LLAMA_SERVER")
        .unwrap_or_else(|| "build/qrox/bin/llama-server".into());
    let port = std::env::var("QROX_PORT")
        .unwrap_or_else(|_| "8080".into())
        .parse::<u16>()
        .map_err(|_| io::ErrorKind::InvalidInput)?;
    let mut cmd = Command::new(server);
    cmd.args([
        "-m",
        file,
        "--host",
        "127.0.0.1",
        "--port",
        &port.to_string(),
        "-ngl",
        "0",
        "--jinja",
        "--no-ui",
        "-np",
        &n.to_string(),
        "-c",
        &(8192 * n).to_string(),
    ]);
    if let Ok(t) = std::env::var("QROX_THREADS") {
        let threads = t
            .parse::<std::num::NonZeroUsize>()
            .map_err(|_| io::ErrorKind::InvalidInput)?;
        cmd.arg("-t").arg(threads.to_string());
    }
    let enabled = |key| std::env::var(key).as_deref() == Ok("1");
    let mmap = enabled("QROX_NANO_MMAP");
    if mmap {
        cmd.args(["--load-mode", "mmap", "--no-warmup", "--cache-ram", "0"]);
    }
    if mmap || enabled("QROX_NANO_HEAD") || enabled("QROX_NANO_MXFP4") {
        cmd.arg("--no-repack");
    }
    Err(cmd.exec())
}
