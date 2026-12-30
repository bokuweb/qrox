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
    // llama.cpp selects -tb for any multi-token graph, including parallel decode.
    for (key, flag) in [("QROX_THREADS", "-t"), ("QROX_NANO_BATCH_THREADS", "-tb")] {
        if let Ok(t) = std::env::var(key) {
            let threads = t
                .parse::<std::num::NonZeroUsize>()
                .map_err(|_| io::ErrorKind::InvalidInput)?;
            cmd.arg(flag).arg(threads.to_string());
        }
    }
    let enabled = |key| std::env::var(key).as_deref() == Ok("1");
    let mmap = enabled("QROX_NANO_MMAP");
    if mmap {
        cmd.args(["--load-mode", "mmap", "--no-warmup", "--cache-ram", "0"]);
    }
    let pack16 = matches!(
        std::env::var("QROX_NANO_PACK16").as_deref(),
        Ok("1" | "test-scalar")
    );
    if !pack16
        && !enabled("QROX_NANO_HEAD16")
        && !enabled("QROX_NANO_BODY16")
        && !enabled("QROX_NANO_RETURN16")
        && (mmap
            || enabled("QROX_NANO_DENSE")
            || enabled("QROX_NANO_HEAD")
            || enabled("QROX_NANO_MXFP4"))
    {
        cmd.arg("--no-repack");
    }
    if let Some(value) = std::env::var_os("QROX_NANO_COPY") {
        let limit = if std::env::var("QROX_NANO_CONSENSUS").as_deref() == Ok("sequence") {
            31
        } else {
            16
        };
        let depth = value
            .to_str()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|n| (1..=limit).contains(n))
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("expected QROX_NANO_COPY=1..{limit}"),
                )
            })?;
        if std::env::var_os("QROX_NANO_MTP").is_some() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "select either Nano copy or MTP",
            ));
        }
        cmd.args([
            "--spec-type",
            "ngram-simple",
            "--spec-ngram-simple-size-n",
            "3",
            "--spec-ngram-simple-size-m",
        ])
        .arg(depth.to_string());
    }
    if let Some(path) = std::env::var_os("QROX_NANO_MTP") {
        let depth = std::env::var("QROX_NANO_DRAFT").unwrap_or_else(|_| "1".into());
        if !matches!(depth.as_str(), "1" | "2" | "3" | "4") || layers != 28 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "expected Nano 95B and draft depth 1..4",
            ));
        }
        let mut draft = BufReader::with_capacity(256 * 1024, File::open(&path)?);
        let size = draft.get_ref().metadata()?.len();
        super::gguf::Index::scan(&mut draft)?.nano_mtp(size)?;
        cmd.args(["--spec-type", "draft-mtp", "--spec-draft-model"])
            .arg(path)
            .args([
                "--spec-draft-ngl",
                "0",
                "--spec-draft-n-max",
                &depth,
                "--spec-draft-n-min",
                "1",
            ]);
        if let Ok(t) = std::env::var("QROX_THREADS") {
            cmd.arg("--spec-draft-threads").arg(t);
        }
    }
    Err(cmd.exec())
}
