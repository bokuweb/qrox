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
pub(super) fn run(model: std::ffi::OsString, slots: usize, fixture: bool) -> Result<()> {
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
        let outcome = super::probe(port, fixture, slots, variant);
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
