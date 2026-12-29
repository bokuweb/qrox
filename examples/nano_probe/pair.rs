//! Run the two servers sequentially. Only the child we launched is reaped.
use super::{json, Command, Instant, Result, Stdio};
use std::{
    io::{Read, Write},
    net::{TcpListener, TcpStream},
    process::Child,
    time::Duration,
};

struct Server(Child);
impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}
impl Server {
    fn ready(&mut self, port: u16, start: Instant) -> Result<()> {
        let timeout = Duration::from_secs(2);
        while start.elapsed() < Duration::from_secs(600) {
            if let Some(status) = self.0.try_wait()? {
                return Err(format!("server exited during startup ({status})").into());
            }
            if let Ok(mut s) = TcpStream::connect_timeout(&([127, 0, 0, 1], port).into(), timeout) {
                s.set_read_timeout(Some(timeout))?;
                s.set_write_timeout(Some(timeout))?;
                let mut status = [0; 12];
                if s.write_all(
                    b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
                )
                .is_ok()
                    && s.read_exact(&mut status).is_ok()
                    && &status == b"HTTP/1.1 200"
                {
                    return Ok(());
                }
            }
            std::thread::sleep(Duration::from_millis(250));
        }
        Err("server not ready in 600 seconds".into())
    }
    fn finish(self) -> Result<i64> {
        let pid = self.0.id() as libc::pid_t;
        // SAFETY: the owned child has not been waited on. wait4 fills usage on success.
        unsafe {
            if libc::kill(pid, libc::SIGTERM) != 0 {
                return Err(std::io::Error::last_os_error().into());
            }
            let mut usage: libc::rusage = std::mem::zeroed();
            let mut status = 0;
            let start = Instant::now();
            loop {
                let r = libc::wait4(pid, &mut status, libc::WNOHANG, &mut usage);
                if r == pid {
                    break;
                }
                if r < 0 {
                    return Err(std::io::Error::last_os_error().into());
                }
                if start.elapsed() > Duration::from_secs(30) {
                    return Err("server shutdown timed out".into());
                }
                std::thread::sleep(Duration::from_millis(50));
            }
            // wait4 reaped this PID. Do not signal it again.
            std::mem::forget(self);
            if status != 0
                && !(libc::WIFSIGNALED(status) && libc::WTERMSIG(status) == libc::SIGTERM)
            {
                return Err(format!("server ended with wait status {status}").into());
            }
            Ok(usage.ru_maxrss as i64 * if cfg!(target_os = "macos") { 1 } else { 1024 })
        }
    }
}
pub(super) fn run(
    model: std::ffi::OsString,
    min: usize,
    slots: usize,
    fixture: bool,
) -> Result<()> {
    let launcher = std::env::current_exe()?
        .parent()
        .and_then(|p| p.parent())
        .ok_or("missing target directory")?
        .join("qrox");
    let mut passed = true;
    let variants = match std::env::var("QROX_PROBE_ORDER").as_deref() {
        Ok("qrox-first") => ["qrox", "base"],
        Ok("base-first") | Err(std::env::VarError::NotPresent) => ["base", "qrox"],
        _ => return Err("expected QROX_PROBE_ORDER=base-first or qrox-first".into()),
    };
    for variant in variants {
        let port = TcpListener::bind(("127.0.0.1", 0))?.local_addr()?.port();
        let start = Instant::now();
        let mut server = Server(
            Command::new(&launcher)
                .arg(&model)
                .arg("--nano-server")
                .arg(slots.to_string())
                .env("QROX_PORT", port.to_string())
                .env(
                    "QROX_LLAMA_SERVER",
                    format!("build/{variant}/bin/llama-server"),
                )
                .stdout(Stdio::from(std::io::stderr()))
                .spawn()?,
        );
        server.ready(port, start)?;
        let startup = start.elapsed().as_millis();
        let outcome = super::probe(port, fixture, min, slots, variant);
        let rss = server.finish()?;
        println!(
            "{}",
            json!({"server":variant,"startup_ms":startup,"peak_rss_bytes":rss,"slots":slots,"fixture":fixture})
        );
        passed &= outcome?;
    }
    if !passed {
        return Err("response mismatch".into());
    }
    Ok(())
}

#[test]
#[ignore = "requires build/nano-fixture.gguf and QROX_NANO_MTP"]
fn nano_mtp_cache() -> Result<()> {
    use std::io::{BufRead, BufReader};
    let draft = std::env::var_os("QROX_NANO_MTP").expect("set QROX_NANO_MTP");
    let run = |mode: &str| -> Result<Vec<String>> {
        let port = TcpListener::bind(("127.0.0.1", 0))?.local_addr()?.port();
        let mut server = Server(
            Command::new("build/qrox/bin/llama-server")
                .args([
                    "-m",
                    "build/nano-fixture.gguf",
                    "-ngl",
                    "0",
                    "--jinja",
                    "--no-ui",
                    "-np",
                    "1",
                    "-c",
                    "8192",
                    "--no-warmup",
                    "--no-repack",
                    "--spec-type",
                    "draft-mtp",
                    "--spec-draft-model",
                ])
                .arg(&draft)
                .args([
                    "--spec-draft-ngl",
                    "0",
                    "--spec-draft-n-max",
                    "1",
                    "--spec-draft-n-min",
                    "1",
                    "--spec-draft-threads",
                    "2",
                    "-t",
                    "2",
                    "--port",
                ])
                .arg(port.to_string())
                .env("QROX_NANO_MTP_CACHE", mode)
                .env("QROX_NANO_MXFP4", "1")
                .env("QROX_NANO_HEAD", "1")
                .env("QROX_TRACE", "types")
                .env("QROX_MTP_TRACE", "1")
                .env("QROX_MTP_TIMING", "1")
                .env("QROX_MTP_CALIBRATE", "1")
                .stdout(Stdio::null())
                .stderr(Stdio::piped())
                .spawn()?,
        );
        let log = BufReader::new(server.0.stderr.take().unwrap());
        let reader = std::thread::spawn(move || {
            log.lines()
                .map_while(std::result::Result::ok)
                .filter(|s| s.starts_with("QROX_"))
                .collect::<Vec<_>>()
        });
        server.ready(port, Instant::now())?;
        let passed = super::probe(port, true, 1, 1, "external")?;
        server.finish()?;
        assert!(passed);
        let lines = reader.join().unwrap();
        let mut graph = Vec::new();
        let mut timings = Vec::new();
        let mut candidates = Vec::new();
        for line in &lines {
            if line == "QROX_GRAPH_BEGIN" {
                graph.clear();
            }
            if line.starts_with("QROX_OP ") {
                graph.push(line.as_str());
            }
            if line.starts_with("QROX_MTP_US cache ") {
                timings.push(line.split_whitespace().last().unwrap().parse::<u64>()?);
                assert!(graph.iter().any(|op| op.starts_with("QROX_OP SET_ROWS 3 ")));
                assert_eq!(
                    graph.iter().any(|op| op.contains("FLASH_ATTN_EXT")),
                    mode == "0"
                );
                if mode == "1" {
                    assert!(!graph.iter().any(|op| op.contains("MXFP4")));
                }
            }
            if line.starts_with("QROX_MTP_CAND ") || line.starts_with("QROX_MTP_ACCEPT ") {
                candidates.push(line.clone());
            }
        }
        assert!(candidates.iter().any(|s| s.starts_with("QROX_MTP_CAND ")));
        assert!(!timings.is_empty());
        eprintln!(
            "cache={mode} calls={} total_us={} samples={timings:?}",
            timings.len(),
            timings.iter().sum::<u64>()
        );
        Ok(candidates)
    };
    let baseline = run("0")?;
    assert_eq!(baseline, run("1")?);
    assert_eq!(run("1")?, run("0")?);
    Ok(())
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
#[ignore = "requires build/nano-fixture.gguf and patched server"]
fn nano_pin_q8() -> Result<()> {
    use std::os::unix::process::CommandExt;
    for (mode, limited) in [("0", false), ("1", false), ("1", true)] {
        let port = TcpListener::bind(("127.0.0.1", 0))?.local_addr()?.port();
        let mut command = Command::new("build/qrox/bin/llama-server");
        command
            .args([
                "-m",
                "build/nano-fixture.gguf",
                "-ngl",
                "0",
                "--jinja",
                "--no-ui",
                "-np",
                "1",
                "-c",
                "8192",
                "--load-mode",
                "mmap",
                "--no-warmup",
                "--no-repack",
                "-t",
                "2",
                "--port",
            ])
            .arg(port.to_string())
            .env("QROX_NANO_PIN_Q8", mode)
            .stdout(Stdio::null())
            .stderr(Stdio::piped());
        if limited {
            // Only the forked child changes its lock budget.
            unsafe {
                command.pre_exec(|| {
                    let lim = libc::rlimit {
                        rlim_cur: 0,
                        rlim_max: 0,
                    };
                    if libc::setrlimit(libc::RLIMIT_MEMLOCK, &lim) != 0 {
                        return Err(std::io::Error::last_os_error());
                    }
                    Ok(())
                });
            }
        }
        let mut server = Server(command.spawn()?);
        let mut stderr = server.0.stderr.take().unwrap();
        let reader = std::thread::spawn(move || {
            let mut log = String::new();
            stderr.read_to_string(&mut log).unwrap();
            log
        });
        server.ready(port, Instant::now())?;
        let passed = super::probe(port, true, 1, 1, "external")?;
        server.finish()?;
        assert!(passed);
        let log = reader.join().unwrap();
        let stats = log
            .lines()
            .find_map(|line| line.strip_prefix("QROX_PIN_Q8 "));
        if mode == "0" {
            assert!(stats.is_none());
            continue;
        }
        let values = stats
            .expect("missing pin statistics")
            .split_whitespace()
            .map(str::parse::<u64>)
            .collect::<std::result::Result<Vec<_>, _>>()?;
        eprintln!("limited={limited} pin={values:?}");
        let [count, bytes, error] = values[..] else {
            panic!("invalid pin statistics")
        };
        assert_eq!(count == 0, bytes == 0);
        assert!(bytes <= 6 << 30);
        assert!(bytes > 0 || error != 0);
        if limited {
            assert_eq!(bytes, 0);
            assert_ne!(error, 0);
        }
    }
    Ok(())
}
