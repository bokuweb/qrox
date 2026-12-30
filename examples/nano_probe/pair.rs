//! Run the two servers sequentially. Only the child we launched is reaped.
use super::{json, Command, Instant, Result, Stdio};
use std::{
    io::{Read, Write},
    net::{TcpListener, TcpStream},
    process::Child,
    time::Duration,
};

fn peak_rss_bytes(usage: &libc::rusage) -> i64 {
    usage.ru_maxrss as i64 * if cfg!(target_os = "macos") { 1 } else { 1024 }
}

fn cpu_us(t: libc::timeval) -> i64 {
    t.tv_sec as i64 * 1_000_000 + t.tv_usec as i64
}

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
    fn finish(self) -> Result<libc::rusage> {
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
            Ok(usage)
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
    let flag = |key: &str| -> Result<bool> {
        Ok(match std::env::var(key).as_deref() {
            Ok("1") => true,
            Ok("0") | Err(std::env::VarError::NotPresent) => false,
            _ => return Err(format!("expected {key}=0 or 1").into()),
        })
    };
    let parallel = flag("QROX_PROBE_PARALLEL")?;
    let base_repack = parallel || flag("QROX_PROBE_BASE_REPACK")?;
    if parallel && fixture {
        return Err("parallel preset requires real Nano 95B".into());
    }
    let head16 = parallel || flag("QROX_PROBE_HEAD16")?;
    let return16 = parallel || flag("QROX_PROBE_RETURN16")?;
    let body16 = parallel || flag("QROX_PROBE_BODY16")?;
    let explicit_lanes = flag("QROX_PROBE_LANES16")?;
    let dot16 = match std::env::var_os("QROX_PROBE_DOT16") {
        None => parallel && slots == 8 && !explicit_lanes,
        Some(_) => flag("QROX_PROBE_DOT16")?,
    };
    let ready = match std::env::var_os("QROX_PROBE_DOT_READY") {
        None => dot16,
        Some(_) => flag("QROX_PROBE_DOT_READY")?,
    };
    if ready && !dot16 {
        return Err("DOT_READY requires DOT16".into());
    }
    if dot16 && (fixture || !parallel || explicit_lanes) {
        return Err("DOT16 requires a real parallel probe without explicit LANES16".into());
    }
    let lanes16 = !dot16 && (parallel || explicit_lanes);
    if lanes16 && !(head16 || body16 || return16) {
        return Err("LANES16 requires HEAD16, BODY16 or RETURN16".into());
    }
    let packed = match std::env::var("QROX_PROBE_PACK16").as_deref() {
        Ok("1") => Some("1"),
        Ok("test-scalar") if fixture => Some("test-scalar"),
        Ok("0") | Err(std::env::VarError::NotPresent) => None,
        _ => {
            return Err("expected QROX_PROBE_PACK16=0 or 1 (test-scalar for fixtures only)".into())
        }
    };
    let sequence = match std::env::var("QROX_PROBE_SEQUENCE").as_deref() {
        Ok("1") if !fixture => true,
        Ok("0") | Err(std::env::VarError::NotPresent) => false,
        _ => return Err("expected QROX_PROBE_SEQUENCE=0 or 1 (real model only)".into()),
    };
    let pair = std::env::var("QROX_PROBE_PAIR").as_deref() == Ok("1");
    let depth = match std::env::var("QROX_PROBE_PAIR_DEPTH") {
        Err(std::env::VarError::NotPresent) => {
            if pair {
                31
            } else {
                15
            }
        }
        Ok(d) if pair && sequence => d
            .parse::<u64>()
            .ok()
            .filter(|n| (1..=31).contains(n))
            .ok_or("expected QROX_PROBE_PAIR_DEPTH=1..31")?,
        _ => return Err("QROX_PROBE_PAIR_DEPTH requires PAIR and SEQUENCE".into()),
    };
    let online = sequence && std::env::var("QROX_ADAPT_COPY").as_deref() == Ok("online");
    if sequence && (packed.is_some() || std::env::var_os("QROX_NANO_MTP").is_some()) {
        return Err("run the sequence comparison separately from PACK16 and MTP".into());
    }
    if (parallel || packed.is_some())
        && ["QROX_NANO_COPY", "QROX_NANO_MTP"]
            .iter()
            .any(|k| std::env::var_os(k).is_some())
    {
        return Err(
            "parallel or PACK16 comparison requires ordinary decoding, unset QROX_NANO_COPY and QROX_NANO_MTP"
                .into(),
        );
    }
    for variant in variants {
        let port = TcpListener::bind(("127.0.0.1", 0))?.local_addr()?.port();
        let start = Instant::now();
        let mut cmd = Command::new(&launcher);
        cmd.arg(&model)
            .arg(if parallel && variant == "qrox" {
                "--nano-parallel"
            } else {
                "--nano-server"
            })
            .env(
                "QROX_NANO_STOCK_REPACK",
                if base_repack && variant == "base" {
                    "1"
                } else {
                    "0"
                },
            )
            .arg(slots.to_string())
            .env("QROX_PORT", port.to_string())
            .env(
                "QROX_LLAMA_SERVER",
                format!("build/{variant}/bin/llama-server"),
            )
            .stdout(Stdio::from(std::io::stderr()));
        let check_head = head16 && variant == "qrox";
        let check_return = return16 && variant == "qrox";
        let check_body = body16 && variant == "qrox";
        cmd.env_remove("QROX_NANO_HEAD16")
            .env_remove("QROX_NANO_BODY16")
            .env_remove("QROX_NANO_RETURN16")
            .env_remove("QROX_NANO_LANES16")
            .env_remove("QROX_NANO_DOT16")
            .env_remove("QROX_NANO_DOT_READY");
        let check_dot = dot16 && variant == "qrox";
        let check_ready = ready && check_dot;
        if check_dot {
            cmd.env("QROX_NANO_DOT16", "1")
                .env("QROX_NANO_DOT_READY", if ready { "1" } else { "0" });
        }
        let check_lanes = lanes16 && variant == "qrox";
        if check_lanes {
            cmd.env("QROX_NANO_LANES16", "1")
                .env("QROX_NANO_DOT16", "0");
        }
        if head16 || body16 || return16 {
            if check_return {
                cmd.env("QROX_NANO_RETURN16", "1").stderr(Stdio::piped());
            }
            if check_body {
                cmd.env("QROX_NANO_BODY16", "1").stderr(Stdio::piped());
            }
            cmd.env("QROX_NANO_MMAP", "1");
            if check_head {
                cmd.env("QROX_NANO_HEAD16", "1").stderr(Stdio::piped());
            }
        }
        let check_online = online && variant == "qrox";
        if sequence {
            cmd.env("QROX_NANO_MMAP", "1")
                .env_remove("QROX_NANO_PACK16")
                .env_remove("QROX_NANO_COPY")
                .env_remove("QROX_NANO_REPLAY")
                .env_remove("QROX_ADAPT_COPY")
                .env_remove("QROX_COPY_REPLAY");
            if variant == "qrox" {
                if check_online {
                    cmd.env("QROX_ADAPT_COPY", "online").stderr(Stdio::piped());
                }
                let alignment = match std::env::var("QROX_NANO_ALIGN").as_deref() {
                    Ok("tools") => "tools",
                    Ok("group") => "group",
                    Ok("gain") => "gain",
                    Ok("refill") => "refill",
                    Ok("1") | Err(std::env::VarError::NotPresent) => "1",
                    _ => return Err(
                        "sequence probe expects QROX_NANO_ALIGN=1, tools, group, gain or refill"
                            .into(),
                    ),
                };
                cmd.stderr(Stdio::piped())
                    .env("QROX_NANO_COPY", depth.to_string())
                    .env("QROX_NANO_REPLAY", "1")
                    .env("QROX_NANO_ALIGN", alignment)
                    .env("QROX_NANO_CONSENSUS", "sequence");
            }
        }
        if parallel {
            cmd.env_remove("QROX_NANO_PACK16")
                .env_remove("QROX_NANO_PROFILE");
            // Never inherit diagnostic overhead in throughput runs.
            if variant == "qrox" {
                if let Some(mode) = std::env::var_os("QROX_PROBE_PROFILE") {
                    cmd.env("QROX_NANO_PROFILE", mode);
                }
            }
        }
        let check_packed = packed.is_some() && variant == "qrox";
        if let Some(pack) = packed {
            // Both servers use mmap. Stock repacking is controlled separately.
            cmd.env("QROX_NANO_MMAP", "1")
                .env_remove("QROX_NANO_PACK16");
            if check_packed {
                cmd.env("QROX_NANO_PACK16", pack)
                    .env("QROX_NANO_RANGES", "1")
                    .env("QROX_NANO_PREPARE", "0")
                    .stderr(Stdio::piped());
                for name in ["DENSE", "HEAD", "SINGLE", "WIDE"] {
                    cmd.env(format!("QROX_NANO_{name}"), "1");
                }
            }
        }
        let mut server = Server(cmd.spawn()?);
        let markers = server.0.stderr.take().map(|stderr| {
            std::thread::spawn(move || {
                use std::io::{BufRead, BufReader};
                let mut active = [false; 17];
                for line in BufReader::new(stderr).split(b'\n') {
                    let line = line?;
                    let line = String::from_utf8_lossy(&line);
                    eprintln!("{line}");
                    active[16] |= line.contains("Rust Nano MXFP4 cols=8 queue=1");
                    active[15] |= line.contains("Rust Nano MXFP4 cols=8 queue=0");
                    active[14] |= line.contains("Rust MXFP4 expert tiles active");
                    active[13] |= line.contains("Rust Nano dot16 short8 active");
                    active[12] |= line.contains("Rust Nano dot16 panels8 active");
                    active[11] |= line.contains("Rust Nano dot16 input8 active");
                    active[10] |= line.contains("Rust Nano sequence drafts active");
                    active[9] |= line.contains("Rust Nano dot16 prepared active");
                    active[8] |= line.contains("Rust Nano dot16 active");
                    active[7] |= line.contains("Rust Nano lanes16 active");
                    active[6] |= line.contains("Rust Nano return16 active");
                    active[5] |= line.contains("Rust Nano body16 active");
                    active[4] |= line.contains("Rust Nano head16 active");
                    active[3] |= line.contains("Rust online COPY policy active");
                    // The range path bypasses the generic packed GEMV logger.
                    active[0] |= line.contains("Rust Nano packed16 ranges active");
                    if line.contains("Rust Nano Q8 ") {
                        active[1] |= line.contains("active (1 columns)");
                        active[2] |= !line.contains("active (1 columns)");
                    }
                }
                Ok::<_, std::io::Error>(active)
            })
        });
        server.ready(port, start)?;
        let startup = start.elapsed().as_millis();
        let outcome = super::probe(
            port,
            fixture,
            min,
            slots,
            variant,
            (sequence && variant == "qrox").then_some(depth),
        );
        let usage = server.finish()?;
        if let Some(reader) = markers {
            let [ranges, single, multi, adaptive, head_active, body_active, return_active, lanes_active, dot_active, ready_active, sequence_active, input8_active, panels8_active, short8_active, mx_active, tiles8, queue8] =
                reader.join().map_err(|_| "kernel log reader failed")??;
            println!(
                "{}",
                json!({"server":variant, "fixture":fixture, "pack16_ranges":ranges, "q8_single":single, "q8_multi":multi, "online_copy":adaptive,"head16":head_active,"body16":body_active,"return16":return_active,"lanes16":lanes_active,"dot16":dot_active,"dot_ready":ready_active,"dot_input8":input8_active,"dot_panels8":panels8_active,"dot_short8":short8_active,"mxfp4":mx_active,"mxfp4_tiles8":tiles8,"mxfp4_queue8":queue8,"sequence":sequence_active})
            );
            if sequence && variant == "qrox" && !sequence_active {
                return Err("missing sequence draft marker".into());
            }
            if check_ready != ready_active {
                return Err("unexpected Nano dot16 prepared compute marker state".into());
            }
            if check_dot != dot_active {
                return Err("unexpected Nano dot16 compute marker state".into());
            }
            if check_lanes != lanes_active {
                return Err("unexpected Nano lanes16 compute marker state".into());
            }
            if check_return && !return_active {
                return Err("missing Nano return16 compute marker".into());
            }
            if check_body && !body_active {
                return Err("missing Nano body16 compute marker".into());
            }
            if check_head && !head_active {
                return Err("missing Nano head16 compute marker".into());
            }
            if check_online && !adaptive {
                return Err("missing online COPY activation marker".into());
            }
            if check_packed
                && (!ranges || !(single || multi || (head_active && body_active && return_active)))
            {
                return Err("missing PACK16 range partition or Q8 activation marker".into());
            }
        }
        println!(
            "{}",
            json!({
                "server":variant, "startup_ms":startup,"base_repack":base_repack,"parallel_preset":parallel, "slots":slots, "fixture":fixture,
                "peak_rss_bytes":peak_rss_bytes(&usage),
                "process_major_faults":usage.ru_majflt, "process_minor_faults":usage.ru_minflt,
                "process_user_us":cpu_us(usage.ru_utime), "process_system_us":cpu_us(usage.ru_stime)
            })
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
    let run = |mode: &str, vocab: &str| -> Result<Vec<String>> {
        let port = TcpListener::bind(("127.0.0.1", 0))?.local_addr()?.port();
        let mut server = Server(
            Command::new("build/qrox/bin/llama-server")
                .args([
                    "-m",
                    "build/nano-fixture.gguf",
                    "--load-mode",
                    "mmap",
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
                .env("QROX_NANO_MTP_VOCAB", vocab)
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
        let passed = super::probe(port, true, 1, 1, "external", None)?;
        server.finish()?;
        assert!(passed);
        let lines = reader.join().unwrap();
        let limited = vocab == "32768";
        assert_eq!(
            lines
                .iter()
                .any(|s| s.starts_with("QROX_NANO_MTP_VOCAB_GRAPH ")),
            limited
        );
        let mut graph = Vec::new();
        let mut timings = Vec::new();
        let mut candidates = Vec::new();
        let mut draft_us = Vec::new();
        for line in &lines {
            if let Some(us) = line.strip_prefix("QROX_MTP_US draft 1 ") {
                assert_eq!(
                    graph
                        .iter()
                        .any(|op: &&str| op.starts_with("QROX_OP Q8_OUTPUT_")),
                    !limited
                );
                draft_us.push(us.parse::<u64>()?);
            }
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
                if limited && line.starts_with("QROX_MTP_CAND ") {
                    let id = line.split_whitespace().nth(4).unwrap().parse::<u32>()?;
                    assert!(id < 32768);
                }
                candidates.push(line.clone());
            }
        }
        assert!(candidates.iter().any(|s| s.starts_with("QROX_MTP_CAND ")));
        assert!(!timings.is_empty());
        assert!(!draft_us.is_empty());
        draft_us.sort_unstable();
        eprintln!(
            "cache={mode} limited={limited} draft_calls={} draft_p50_us={}",
            draft_us.len(),
            draft_us[(draft_us.len() - 1) / 2]
        );
        eprintln!(
            "cache={mode} calls={} total_us={} samples={timings:?}",
            timings.len(),
            timings.iter().sum::<u64>()
        );
        Ok(candidates)
    };
    let baseline = run("0", "")?;
    assert_eq!(baseline, run("1", "invalid")?);
    assert_eq!(run("1", "32768")?, run("0", "32768")?);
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
        let passed = super::probe(port, true, 1, 1, "external", None)?;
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

#[test]
#[ignore = "requires qrox launcher, both servers and build/nano-fixture.gguf"]
fn nano_suffix_replay() -> Result<()> {
    let launcher = nano_launcher()?;
    let seq = [100, 101, 4, 9, 64925, 32, 3745, 1328, 1557, 1055, 1125, 2];
    // A closer, shorter match predicts the wrong function name.
    let decoy = [&seq[..], &[200, 101, 4, 9, 400, 401, 402, 403]].concat();
    let partial = [&seq[..5], &[400, 401, 402, 403]].concat();
    let twice = seq.repeat(2);
    for (variant, copy, mode) in [
        ("base", false, "0"),
        ("base", true, "0"),
        ("qrox", true, "0"),
        ("qrox", true, "1"),
        ("qrox", true, "anchor"),
        ("qrox", true, "hybrid"),
        ("qrox", true, "align"),
    ] {
        let port = TcpListener::bind(("127.0.0.1", 0))?.local_addr()?.port();
        let mut cmd = Command::new(&launcher);
        let slots = if mode == "align" { "2" } else { "1" };
        cmd.args(["build/nano-fixture.gguf", "--nano-server", slots])
            .env("QROX_NANO_ALIGN", if mode == "align" { "1" } else { "0" })
            .env(
                "QROX_LLAMA_SERVER",
                format!("build/{variant}/bin/llama-server"),
            )
            .env("QROX_PORT", port.to_string())
            .env("QROX_THREADS", "2")
            .env("QROX_NANO_MMAP", "1")
            .env_remove("QROX_NANO_COPY")
            .env("QROX_NANO_CONSENSUS", mode)
            .env_remove("QROX_NANO_MTP")
            .env_remove("QROX_ADAPT_COPY")
            .stdout(Stdio::null());
        if copy {
            cmd.env("QROX_NANO_COPY", "7");
        }
        let mut server = Server(cmd.spawn()?);
        server.ready(port, Instant::now())?;
        for (prefix, accepted) in [
            (&twice[..], 7),
            (&seq[..], 7),
            (&decoy[..], 7),
            (&partial[..], 1),
            (&[][..], 0),
        ] {
            let prompt = [&[1][..], prefix, &seq[..3]].concat();
            let body = json!({"prompt":prompt,"temperature":0,"n_predict":12,"cache_prompt":false,"return_tokens":true});
            let reply = post_json(port, "completion", body)?;
            assert_eq!(reply["tokens"], json!(&seq[3..]));
            let t = &reply["timings"];
            let count = |key: &str| t[key].as_u64().unwrap_or_default();
            let stats = (count("draft_n"), count("draft_n_accepted"));
            eprintln!(
                "{variant} copy={copy} consensus={mode} prefix={} drafts={stats:?} ms={}",
                prefix.len(),
                t["predicted_ms"]
            );
            if mode == "hybrid" {
                if prefix.len() >= 8 && prefix.starts_with(&seq[..8]) {
                    assert!(stats.1 > 0);
                } else {
                    assert_eq!(stats, (0, 0));
                }
            } else if mode == "anchor" {
                assert_eq!(stats, (0, 0));
            } else if !copy || prefix.is_empty() || (mode == "1" && prefix != twice) {
                assert_eq!(stats, (0, 0));
            } else if variant == "qrox" {
                assert_eq!(stats, (7, accepted));
            } else {
                assert!(stats.0 > 0);
            }
        }
        if mode == "align" {
            let repeated = [&[1][..], &seq[..], &seq[..3]].concat();
            let fresh = [&[1][..], &[200; 12], &seq[..3]].concat();
            for (second, expected) in [(&fresh, 0), (&repeated, 7)] {
                let body = json!({
                    "prompt": [&repeated, second], "temperature": 0,
                    "n_predict": 12, "cache_prompt": false, "return_tokens": true
                });
                let batch = post_json(port, "completion", body)?;
                let replies = batch.as_array().unwrap();
                assert_eq!(replies.len(), 2);
                for reply in replies {
                    assert_eq!(reply["tokens"], json!(&seq[3..]));
                    for key in ["draft_n", "draft_n_accepted"] {
                        assert_eq!(reply["timings"][key].as_u64().unwrap_or_default(), expected);
                    }
                }
            }
        }
        if mode == "anchor" {
            // The two example values and the current value differ in length.
            // Token 9 is the delimiter sampled by the target.
            for valid in [true, false] {
                let mut example = seq[3..].to_vec();
                if !valid {
                    example[1] = 400;
                }
                let prompt = [
                    &[1, 100, 101, 42][..],
                    &example,
                    &[100, 101, 51, 52],
                    &example,
                    &seq[..3],
                ]
                .concat();
                let reply = post_json(
                    port,
                    "completion",
                    json!({"prompt":prompt,"temperature":0,"n_predict":12,"cache_prompt":false,"return_tokens":true}),
                )?;
                assert_eq!(reply["tokens"], json!(&seq[3..]));
                let t = &reply["timings"];
                let count = |k: &str| t[k].as_u64().unwrap_or_default();
                let stats = (count("draft_n"), count("draft_n_accepted"));
                eprintln!("anchor valid={valid} stats={stats:?}");
                // A wrong first guess is rejected. Once the target restores
                // context, a second draft recovers five correct tokens.
                assert_eq!(stats, if valid { (7, 7) } else { (14, 5) });
            }
        }
        server.finish()?;
    }
    Ok(())
}

fn post_json(port: u16, path: &str, body: serde_json::Value) -> Result<serde_json::Value> {
    let response = Command::new("curl")
        .args([
            "-qfsS",
            "--noproxy",
            "*",
            "--max-time",
            "600",
            "-H",
            "Content-Type: application/json",
            "-d",
        ])
        .arg(body.to_string())
        .arg(format!("http://127.0.0.1:{port}/{path}"))
        .output()?;
    if !response.status.success() {
        return Err(format!("request to {path} failed: {}", response.status).into());
    }
    Ok(serde_json::from_slice(&response.stdout)?)
}

#[test]
#[ignore = "requires QROX_NANO_MODEL and both CPU servers"]
fn nano_copy_real() -> Result<()> {
    let prompts = [
        r#"[{"city":"Paris","country":"France","population_rank":1},{"city":"Berlin","country":"Germany","population_rank":1},{"city":"Rome""#,
        "def is_even(x):\n    return x % 2 == 0\n\ndef is_odd(x):\n    return x % 2 == 1\n\ndef is_positive(x):\n    return",
        "The planets in order from the Sun are",
        r#"[{"item":"tea","in_stock":true,"quantity":1},{"item":"green apples","in_stock":true,"quantity":2},{"item":"brown rice""#,
    ];
    compare_copy(
        &prompts,
        &[
            "stock",
            "off",
            "suffix",
            "consensus",
            "anchor",
            "hybrid",
            "repeat",
        ],
        "7",
        48,
    )
}

#[cfg(test)]
const SEQUENCE_PROMPT: &str = r#"[{"code":"A01","status":"available","price":11},{"code":"A02","status":"available","price":12},{"code":"A03","status":"available","price":13},{"code":"A04""#;

#[test]
#[ignore = "requires QROX_NANO_MODEL and both CPU servers"]
fn nano_sequence_real() -> Result<()> {
    compare_copy(
        &[SEQUENCE_PROMPT],
        &["stock", "sequence", "hybrid", "hybrid", "sequence"],
        "15",
        64,
    )
}

#[test]
#[ignore = "requires QROX_NANO_MODEL and both CPU servers"]
fn nano_multi_record_real() -> Result<()> {
    compare_copy(
        &[SEQUENCE_PROMPT],
        &["stock", "sequence", "multi", "multi", "sequence"],
        "15",
        64,
    )
}

#[test]
#[ignore = "requires QROX_NANO_MODEL and both CPU servers"]
fn nano_hint_edges_real() -> Result<()> {
    compare_copy(
        &[SEQUENCE_PROMPT],
        &["stock", "edges", "interior", "interior", "edges"],
        "15",
        64,
    )
}

#[cfg(test)]
const REPEATED_FIELD_PROMPT: &str = "fn read_u8(input: &[u8]) -> u8 {\n    u8::from_le_bytes(input[..1].try_into().unwrap())\n}\n\nfn read_u16(input: &[u8]) -> u16 {\n    u16::from_le_bytes(input[..2].try_into().unwrap())\n}\n\nfn read_u32(input: &[u8])";

#[test]
#[ignore = "requires QROX_NANO_MODEL and both CPU servers"]
fn nano_repeated_field_real() -> Result<()> {
    compare_copy(
        &[REPEATED_FIELD_PROMPT],
        &["stock", "hybrid", "sequence", "sequence", "hybrid"],
        "15",
        64,
    )
}

#[test]
#[ignore = "requires QROX_NANO_MODEL and both CPU servers"]
fn nano_scaled_field_real() -> Result<()> {
    compare_copy(&[REPEATED_FIELD_PROMPT], &["stock", "sequence"], "30", 64)
}

#[test]
#[ignore = "requires QROX_NANO_MODEL and both CPU servers"]
fn nano_mixed_sequence_real() -> Result<()> {
    compare_copy(
        &[
            SEQUENCE_PROMPT,
            REPEATED_FIELD_PROMPT,
            "Translate the following paragraph into French:\nThe old bridge across the river was rebuilt last year. Local residents are now able to walk to the market again.\nTranslation:",
        ],
        &["stock", "sequence"],
        "15",
        64,
    )
}

#[test]
#[ignore = "requires QROX_NANO_MODEL and both CPU servers"]
fn nano_recurrent_replay_real() -> Result<()> {
    compare_copy(
        &[SEQUENCE_PROMPT, REPEATED_FIELD_PROMPT],
        &["stock", "sequence", "replay"],
        "31",
        64,
    )
}

#[test]
#[ignore = "requires QROX_NANO_MODEL and both CPU servers"]
fn nano_aligned_records_real() -> Result<()> {
    compare_copy(
        &[SEQUENCE_PROMPT, REPEATED_FIELD_PROMPT],
        &["stock", "aligned"],
        "30",
        64,
    )
}

#[test]
#[ignore = "requires QROX_NANO_MODEL and the patched CPU server"]
fn nano_mixed_depth_real() -> Result<()> {
    compare_copy(
        &[
            SEQUENCE_PROMPT,
            REPEATED_FIELD_PROMPT,
            "Translate the following paragraph into French:\nThe old bridge across the river was rebuilt last year. Local residents are now able to walk to the market again.\nTranslation:",
            "The planets in order from the Sun are",
        ],
        &["group", "gain", "whole"],
        "31",
        10,
    )
}

#[cfg(test)]
fn compare_copy(prompts: &[&str], modes: &[&str], depth: &str, count: usize) -> Result<()> {
    let model = std::env::var_os("QROX_NANO_MODEL").ok_or("set QROX_NANO_MODEL")?;
    let mut reference = Vec::new();
    let batch = modes.contains(&"aligned") || modes.contains(&"group");
    for &mode in modes {
        let grouped = matches!(mode, "group" | "gain" | "whole");
        let port = TcpListener::bind(("127.0.0.1", 0))?.local_addr()?.port();
        let mut cmd = Command::new(nano_launcher()?);
        cmd.arg(&model)
            .arg("--nano-server")
            .arg(if batch { prompts.len() } else { 1 }.to_string())
            .env(
                "QROX_NANO_ALIGN",
                match mode {
                    "aligned" => "1",
                    "group" => "group",
                    "gain" | "whole" => "gain",
                    _ => "0",
                },
            )
            .env(
                "QROX_LLAMA_SERVER",
                if mode == "stock" {
                    "build/base/bin/llama-server"
                } else {
                    "build/qrox/bin/llama-server"
                },
            )
            .env("QROX_PORT", port.to_string())
            .env("QROX_NANO_MMAP", "1")
            .env_remove("QROX_NANO_COPY")
            .env_remove("QROX_COPY_REPLAY")
            .env(
                "QROX_NANO_REPLAY",
                if grouped || matches!(mode, "aligned" | "replay") {
                    "1"
                } else {
                    "0"
                },
            )
            .env_remove("QROX_NANO_MTP")
            .env_remove("QROX_ADAPT_COPY")
            .env(
                "QROX_NANO_CONSENSUS",
                match mode {
                    "consensus" => "1",
                    "replay" | "aligned" | "group" | "gain" | "whole" => "sequence",
                    "anchor" | "hybrid" | "sequence" => mode,
                    _ => "0",
                },
            )
            .stdout(Stdio::null());
        if grouped {
            cmd.env("QROX_NANO_COPY", depth)
                .env("QROX_NANO_WHOLE", if mode == "whole" { "1" } else { "0" })
                .env("QROX_NANO_GROUP", "0");
        } else if mode == "multi" {
            cmd.env("QROX_NANO_CONSENSUS", "sequence")
                .env("QROX_NANO_COPY", "31");
        } else if matches!(mode, "interior" | "edges") {
            cmd.env("QROX_NANO_CONSENSUS", "sequence")
                .env("QROX_NANO_COPY", depth)
                .env("QROX_NANO_HINT_PAIR", "16")
                .env(
                    "QROX_NANO_HINT_EDGES",
                    if mode == "edges" { "1" } else { "0" },
                )
                .env("QROX_NANO_MXFP4", "1")
                .env("QROX_NANO_QUEUE", "1")
                .env("QROX_NANO_HEAD", "1")
                .env("QROX_NANO_DENSE", "1")
                .env("QROX_NANO_PIPELINE", "1")
                .env("QROX_NANO_PIN_Q8", "1");
        } else if matches!(
            mode,
            "suffix" | "consensus" | "anchor" | "hybrid" | "sequence" | "replay" | "aligned"
        ) {
            cmd.env("QROX_NANO_COPY", depth);
        }
        if grouped || matches!(mode, "aligned" | "replay") {
            cmd.stderr(Stdio::piped());
        }
        let mut server = Server(cmd.spawn()?);
        let replay_log = server.0.stderr.take().map(|mut stderr| {
            std::thread::spawn(move || {
                let mut log = String::new();
                stderr.read_to_string(&mut log).unwrap();
                log
            })
        });
        server.ready(port, Instant::now())?;
        let mut partial = false;
        let mut inputs = Vec::new();
        for text in prompts {
            let prompt = post_json(port, "tokenize", json!({"content":text,"add_special":true}))?;
            inputs.push(prompt["tokens"].clone());
        }
        let mut replies = Vec::new();
        for chunk in inputs.chunks(if batch { inputs.len() } else { 1 }) {
            let prompt = if batch {
                json!(chunk)
            } else {
                chunk[0].clone()
            };
            let reply = post_json(
                port,
                "completion",
                json!({"prompt":prompt,"temperature":0,"n_predict":count,"cache_prompt":false,"return_tokens":true}),
            )?;
            if batch {
                replies.extend(reply.as_array().ok_or("no batch results")?.iter().cloned());
            } else {
                replies.push(reply);
            }
        }
        assert_eq!(replies.len(), prompts.len());
        for (i, reply) in replies.iter().enumerate() {
            let tokens = reply["tokens"].as_array().ok_or("no token IDs")?;
            assert_eq!(tokens.len(), count);
            if mode == "stock" || mode == "group" {
                reference.push(tokens.clone());
            } else {
                if grouped && i < 2 {
                    assert_eq!(reply["timings"]["draft_n_accepted"].as_u64(), Some(8));
                }
                if mode == "replay" {
                    let proposed = reply["timings"]["draft_n"].as_u64().unwrap_or(0);
                    let accepted = reply["timings"]["draft_n_accepted"].as_u64().unwrap_or(0);
                    partial |= accepted > 0 && accepted < proposed;
                }
                if matches!(mode, "multi" | "aligned") {
                    let accepted = reply["timings"]["draft_n_accepted"].as_u64().unwrap_or(0);
                    let min = if mode == "aligned" { 59 } else { 60 };
                    assert!(accepted >= min, "too few accepted candidates: {accepted}");
                }
                assert_eq!(tokens, &reference[i], "greedy mismatch: {mode} prompt {i}");
            }
            eprintln!("mode={mode} prompt={i} timings={}", reply["timings"]);
        }
        if mode == "replay" {
            assert!(partial, "expected both accepted and rejected candidates");
        }
        eprintln!("mode={mode} peak_rss={}", peak_rss_bytes(&server.finish()?));
        if let Some(reader) = replay_log {
            let marker = format!("QROX_NANO_REPLAY active={depth}");
            assert!(
                reader.join().unwrap().lines().any(|line| line == marker),
                "missing {marker}"
            );
        }
    }
    Ok(())
}

#[cfg(test)]
fn nano_launcher() -> Result<std::path::PathBuf> {
    std::env::current_exe()?
        .ancestors()
        .filter(|p| p.ends_with("debug") || p.ends_with("release"))
        .map(|p| p.join("qrox"))
        .find(|p| p.is_file())
        .ok_or_else(|| "build qrox before running the replay test".into())
}

#[test]
#[ignore = "requires QROX_NANO_MODEL and both CPU servers"]
fn nano_sequence_eight_real() -> Result<()> {
    let model = std::env::var_os("QROX_NANO_MODEL").ok_or("set QROX_NANO_MODEL")?;
    let prompts: Vec<_> = ["id", "nr", "no", "key", "item", "k", "idx", "x"]
        .iter()
        .enumerate()
        .map(|(i, key)| {
            let suffix = ["", ",", ",\"", ",\"ok"][i % 4];
            format!(r#"[{{"{key}":1,"ok":true}},{{"{key}":2,"ok":true}},{{"{key}":3{suffix}"#)
        })
        .collect();
    let body = json!({"prompt":prompts,"temperature":0,"n_predict":16,
        "cache_prompt":false,"return_tokens":true});
    let mut reference = Vec::new();
    for (mode, limit, panels) in [
        ("stock", "16", "0"),
        ("sequence", "16", "0"),
        ("pair64", "64", "0"),
        ("wide31", "64", "0"),
        ("pair128", "128", "0"),
        ("pair256", "256", "0"),
        ("panels", "64", "1"),
        ("plain", "16", "0"),
    ] {
        let port = TcpListener::bind(("127.0.0.1", 0))?.local_addr()?.port();
        let mut cmd = Command::new(nano_launcher()?);
        let build = if mode == "stock" { "base" } else { "qrox" };
        cmd.arg(&model)
            .args(["--nano-server", "8"])
            .env(
                "QROX_LLAMA_SERVER",
                format!("build/{build}/bin/llama-server"),
            )
            .env("QROX_PORT", port.to_string())
            .env("QROX_NANO_HINT_PAIR", limit)
            .env("QROX_NANO_PANELS", panels)
            .env_remove("QROX_NANO_COPY")
            .env_remove("QROX_NANO_MTP")
            .env_remove("QROX_ADAPT_COPY")
            .stdout(Stdio::null());
        for flag in [
            "MMAP", "MXFP4", "HEAD", "DENSE", "QUEUE", "PIN_Q8", "PIPELINE",
        ] {
            cmd.env(format!("QROX_NANO_{flag}"), "1");
        }
        if mode != "stock" && mode != "plain" {
            cmd.env(
                "QROX_NANO_COPY",
                if matches!(mode, "wide31" | "pair128" | "pair256") {
                    "31"
                } else {
                    "7"
                },
            )
            .env("QROX_NANO_ALIGN", "1")
            .env("QROX_NANO_CONSENSUS", "sequence");
        }
        let mut server = Server(cmd.spawn()?);
        server.ready(port, Instant::now())?;
        let start = Instant::now();
        let result = post_json(port, "completion", body.clone())?;
        let elapsed = start.elapsed();
        let replies = result.as_array().ok_or("expected array of completions")?;
        assert_eq!(replies.len(), prompts.len());
        for (i, reply) in replies.iter().enumerate() {
            let ids = reply["tokens"].as_array().ok_or("missing token IDs")?;
            assert_eq!(ids.len(), 16);
            if mode == "stock" {
                reference.push(ids.clone());
            } else {
                assert_eq!(ids, &reference[i], "{mode} prompt {i}");
            }
            eprintln!("mode={mode} prompt={i} timings={}", reply["timings"]);
        }
        eprintln!(
            "mode={mode} elapsed={elapsed:?} peak_rss={}",
            peak_rss_bytes(&server.finish()?)
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires qrox launcher, patched server and build/nano-fixture.gguf"]
fn nano_prefix_fanout() -> Result<()> {
    let launcher = nano_launcher()?;
    for cache in [false, true] {
        let port = TcpListener::bind(("127.0.0.1", 0))?.local_addr()?.port();
        let mut cmd = Command::new(&launcher);
        cmd.args(["build/nano-fixture.gguf", "--nano-server", "4"])
            .env("QROX_LLAMA_SERVER", "build/qrox/bin/llama-server")
            .env("QROX_PORT", port.to_string())
            .env("QROX_THREADS", "2")
            .env("LLAMA_ARG_KV_UNIFIED", "1")
            .env("QROX_NANO_MMAP", "1")
            .env("QROX_NANO_COPY", "7")
            .env("QROX_NANO_REPLAY", "1")
            .env("QROX_NANO_PREFIX", "1")
            .env_remove("QROX_NANO_MTP")
            .stdout(Stdio::null());
        let mut server = Server(cmd.spawn()?);
        server.ready(port, Instant::now())?;
        // One longer match must still branch at the first shared boundary.
        let prompts = [[201, 202], [201, 203], [204, 205], [206, 207]]
            .map(|tail| [&[1][..], &[100; 40], &tail, &[101, 4]].concat());
        let batch = post_json(
            port,
            "completion",
            json!({
                "prompt": prompts, "temperature": 0, "n_predict": 12,
                "cache_prompt": cache, "return_tokens": true
            }),
        )?;
        let replies = batch.as_array().unwrap();
        assert_eq!(replies.len(), 4);
        let mut reused = Vec::new();
        for reply in replies {
            assert_eq!(
                reply["tokens"],
                json!([9, 64925, 32, 3745, 1328, 1557, 1055, 1125, 2])
            );
            reused.push(reply["timings"]["cache_n"].as_u64().unwrap());
        }
        reused.sort_unstable();
        assert_eq!(reused, if cache { [0, 41, 41, 41] } else { [0; 4] });
    }
    Ok(())
}

#[test]
#[ignore = "requires qrox launcher, patched server and build/nano-fixture.gguf"]
fn nano_group_replay() -> Result<()> {
    check_group_replay(&[
        ("0", "32", "0", "0"),
        ("1", "32", "0", "0"),
        ("1", "0", "0", "0"),
        ("0", "0", "0", "0"),
        ("1", "0", "refill", "0"),
        ("1", "0", "0", "1"),
        ("0", "0", "0", "1"),
        ("1", "0", "refill", "1"),
    ])
}

#[test]
#[ignore = "requires qrox launcher, patched server and build/nano-fixture.gguf"]
fn nano_sparse_replay() -> Result<()> {
    check_group_replay(&[
        ("1", "0", "refill", "1"),
        ("1", "0", "cap4", "1"),
        ("1", "0", "cap8", "1"),
        ("1", "0", "cap8-panel", "1"),
    ])
}

#[cfg(test)]
fn check_group_replay(cases: &[(&str, &str, &str, &str)]) -> Result<()> {
    let launcher = nano_launcher()?;
    let seq = [100, 101, 4, 9, 64925, 32, 3745, 1328, 1557, 1055, 1125, 2];
    for &(group, checkpoints, align, ragged) in cases {
        let panel = align == "cap8-panel";
        let sparse = matches!(align, "refill" | "cap4" | "cap8");
        let depth = if panel {
            4
        } else if align == "cap4" {
            6
        } else {
            7
        };
        let has_draft = |i: usize| {
            if panel {
                i < 2
            } else if sparse {
                i == 0
            } else {
                i % 2 == 0
            }
        };
        let port = TcpListener::bind(("127.0.0.1", 0))?.local_addr()?.port();
        let mut cmd = Command::new(&launcher);
        cmd.args(["build/nano-fixture.gguf", "--nano-server", "8"])
            .env("QROX_LLAMA_SERVER", "build/qrox/bin/llama-server")
            .env("QROX_PORT", port.to_string())
            .env("QROX_THREADS", "2")
            .env("QROX_NANO_MMAP", "1")
            .env("QROX_NANO_COPY", if panel { "5" } else { "7" })
            .env("QROX_NANO_REPLAY", "1")
            .env("QROX_NANO_GROUP", group)
            .env("QROX_NANO_RAGGED", ragged)
            .env("LLAMA_ARG_CTX_CHECKPOINTS", checkpoints)
            .env("QROX_NANO_QUEUE", "1")
            .env("QROX_NANO_MXFP4", "1")
            .env("QROX_NANO_QUEUE_TRACE", "1")
            .env("QROX_NANO_PREFIX", "0")
            .env("QROX_NANO_BATCH_THREADS", "2")
            .stderr(Stdio::piped())
            .env("QROX_NANO_ALIGN", align)
            .env("QROX_NANO_CONSENSUS", "0")
            .env_remove("QROX_ADAPT_COPY")
            .env_remove("QROX_NANO_MTP")
            .stdout(Stdio::null());
        // The launcher should choose unified KV when grouping is requested.
        // Keep the same layout explicitly for the no-group control.
        if group == "1" {
            cmd.env_remove("LLAMA_ARG_KV_UNIFIED");
        } else {
            cmd.env("LLAMA_ARG_KV_UNIFIED", "1");
        }
        let mut server = Server(cmd.spawn()?);
        let stderr = server.0.stderr.take().unwrap();
        let trace = std::thread::spawn(move || {
            use std::io::{BufRead, BufReader};
            BufReader::new(stderr)
                .lines()
                .map_while(std::result::Result::ok)
                .filter_map(|line| {
                    line.split_once("QROX_NANO_QUEUE 4096 ")?
                        .1
                        .split_whitespace()
                        .next()?
                        .parse::<usize>()
                        .ok()
                })
                .collect::<Vec<_>>()
        });
        server.ready(port, Instant::now())?;
        for reject in [false, true] {
            let mut example = seq;
            if reject {
                example[5..].fill(400);
            }
            let prompts: Vec<_> = (0..8)
                .map(|i| {
                    let prefix = if has_draft(i) { &example } else { &[200; 12] };
                    [&[1][..], prefix, &seq[..3]].concat()
                })
                .collect();
            let start = Instant::now();
            let batch = post_json(
                port,
                "completion",
                json!({
                    "prompt": prompts, "temperature": 0, "n_predict": 12,
                    "cache_prompt": false, "return_tokens": true
                }),
            )?;
            eprintln!(
                "group={group} checkpoints={checkpoints} align={align} ragged={ragged} reject={reject} elapsed={:?}",
                start.elapsed()
            );
            let replies = batch.as_array().unwrap();
            assert_eq!(replies.len(), 8);
            for (i, reply) in replies.iter().enumerate() {
                assert_eq!(reply["tokens"], json!(&seq[3..]));
                let stats = |k: &str| reply["timings"][k].as_u64().unwrap_or_default();
                let expected = if !has_draft(i) {
                    (0, 0)
                } else if reject {
                    (depth, 1)
                } else if panel {
                    // Two rounds trimmed from five to four, with four then two hits.
                    (8, 6)
                } else {
                    // After six hits and the bonus token, three guesses miss at EOS.
                    (if align == "cap4" { 9 } else { depth }, depth)
                };
                assert_eq!((stats("draft_n"), stats("draft_n_accepted")), expected);
            }
        }
        drop(server);
        // The fixture emits one up-projection trace per graph. Without
        // prompt checkpoints the last four tokens stay in the first graph.
        // Recurrent draft rollback must still work on a partial hit.
        let widths = trace.join().unwrap();
        let verify = if panel {
            vec![16]
        } else if align == "cap4" {
            vec![14]
        } else if align == "cap8" {
            vec![15]
        } else if ragged == "1" && !sparse {
            vec![36]
        } else if sparse {
            vec![7, 8]
        } else if group == "1" {
            vec![4, 32]
        } else {
            vec![8, 1, 8, 1, 8, 1, 8, 1]
        };
        let mut expected = Vec::new();
        let plain = if panel {
            6
        } else if sparse {
            7
        } else {
            4
        };
        let mut accepted = [plain; 7];
        if panel {
            accepted[0] = 16;
        } else if align == "cap4" {
            accepted[0] = 11;
        }
        for suffix in [accepted, [8, 8, 8, 8, 8, 8, plain]] {
            if checkpoints == "0" {
                expected.push(128);
            } else {
                expected.extend([96, 32]);
            }
            expected.extend(&verify);
            expected.extend(suffix);
        }
        assert_eq!(widths, expected);
    }
    Ok(())
}

#[test]
#[ignore = "requires qrox launcher, patched server and build/nano-fixture.gguf"]
fn nano_fields_checked_by_target() -> Result<()> {
    let mut reference = Vec::new();
    for enabled in [false, true] {
        let port = TcpListener::bind(("127.0.0.1", 0))?.local_addr()?.port();
        let mut cmd = Command::new(nano_launcher()?);
        cmd.args(["build/nano-fixture.gguf", "--nano-server", "1"])
            .env("QROX_LLAMA_SERVER", "build/qrox/bin/llama-server")
            .env("QROX_PORT", port.to_string())
            .env("QROX_THREADS", "2")
            .env("QROX_NANO_MMAP", "1")
            .env("QROX_NANO_COPY", "31")
            .env("QROX_NANO_CONSENSUS", "sequence")
            .env("QROX_NANO_STEPS", "1")
            .env("QROX_NANO_FIELDS", if enabled { "1" } else { "0" })
            .env_remove("QROX_NANO_MTP")
            .stdout(Stdio::null());
        let mut server = Server(cmd.spawn()?);
        server.ready(port, Instant::now())?;
        // Force compact punctuation on the synthetic fixture. The second
        // proposal conflicts with the grammar and must be rejected.
        let answer = r#"{"city":"Kyoto","country":"Japan"}"#;
        let ids = post_json(
            port,
            "tokenize",
            json!({"content":answer,"add_special":false}),
        )?;
        let bias = ids["tokens"]
            .as_array()
            .unwrap()
            .iter()
            .map(|id| json!([id, 100.0]))
            .collect::<Vec<_>>();
        for (i, prompt) in [
            "City: Kyoto. Country: Japan.",
            "City: Tokyo. Country: Japan.",
            "City: Kyoto. City: Tokyo. Country: Japan.",
        ]
        .iter()
        .enumerate()
        {
            let r = post_json(
                port,
                "completion",
                json!({
                    "prompt":prompt,"temperature":0,"cache_prompt":false,"return_tokens":true,
                    "n_predict":32,"logit_bias":bias,"json_schema":{"type":"object",
                        "properties":{"city":{"type":"string","enum":["Kyoto"]},"country":{"type":"string","enum":["Japan"]}},
                        "required":["city","country"],"additionalProperties":false}
                }),
            )?;
            let t = &r["timings"];
            let drafts = t["draft_n"].as_u64().unwrap_or(0);
            let accepted = t["draft_n_accepted"].as_u64().unwrap_or(0);
            assert_eq!(r["content"], answer);
            if enabled {
                assert_eq!(r["tokens"], reference[i]);
                match i {
                    0 => assert!(drafts > 0 && drafts == accepted),
                    1 => assert!(drafts > accepted),
                    _ => assert_eq!(drafts, 0),
                }
            } else {
                reference.push(r["tokens"].clone());
            }
        }
        let chat = post_json(
            port,
            "v1/chat/completions",
            json!({
                "messages":[{"role":"user","content":"City: Kyoto. Country: Japan."}],
                "temperature":0,"cache_prompt":false,"max_tokens":32,"logit_bias":bias,
                "response_format":{"type":"json_schema","json_schema":{"name":"location","strict":true,
                    "schema":{"type":"object","properties":{
                        "city":{"type":"string","enum":["Kyoto"]},
                        "country":{"type":"string","enum":["Japan"]}},
                        "required":["city","country"],"additionalProperties":false}}}
            }),
        )?;
        assert_eq!(chat["choices"][0]["message"]["content"], answer, "{chat}");
        let count = chat["timings"]["draft_n"].as_u64().unwrap_or(0);
        assert_eq!(count > 0, enabled, "{chat}");
        assert_eq!(
            chat["timings"]["draft_n_accepted"].as_u64().unwrap_or(0),
            count
        );
        let mixed = r#"{"city":"Kyoto","continent":"Asia","country":"Japan"}"#;
        let ids = post_json(
            port,
            "tokenize",
            json!({"content":mixed,"add_special":false}),
        )?;
        let bias = ids["tokens"]
            .as_array()
            .unwrap()
            .iter()
            .map(|id| json!([id, 100.0]))
            .collect::<Vec<_>>();
        let r = post_json(
            port,
            "completion",
            json!({
                "prompt":"City: Kyoto. Country: Japan.","temperature":0,"cache_prompt":false,
                "return_tokens":true,"n_predict":32,"logit_bias":bias,
                "json_schema":{"type":"object","properties":{
                    "city":{"type":"string","enum":["Kyoto"]},
                    "continent":{"type":"string","enum":["Asia","other"]},
                    "country":{"type":"string","enum":["Japan"]}},
                    "required":["country","city","continent"],"additionalProperties":false}
            }),
        )?;
        assert_eq!(r["content"], mixed);
        if enabled {
            assert_eq!(r["tokens"], reference[3]);
            let t = &r["timings"];
            let expected = ids["tokens"].as_array().unwrap().len() as u64 - 3; // opening, decision and separator
            assert_eq!(t["draft_n"], expected);
            assert_eq!(t["draft_n_accepted"], expected);
        } else {
            reference.push(r["tokens"].clone());
        }
    }
    Ok(())
}

#[path = "pair/cpu.rs"]
pub(super) mod cpu;
