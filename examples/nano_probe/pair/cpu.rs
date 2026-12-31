//! Same fixed-length workloads on both CPU servers. Separate short accuracy probe.
use super::{json, peak_rss_bytes, post_json, Command, Instant, Result, Server, TcpListener};
use serde_json::Value;
use std::io::{BufRead, BufReader};

const GROUP_DOWN: &str = "QROX_Q6_GROUP active down";
const PAIR5: &str = "QROX_Q5_PAIR active";
const FOLD: &str = "QROX_Q6_PAIR_FOLD active";
const PAIR: &str = "QROX_Q6_PAIR active";
const PANEL_UP: &str = "QROX_Q6_PANEL active original-gate-up";
const PANEL_DOWN: &str = "QROX_Q6_PANEL active down";
const GGML_EXPERT: &str = "Nano ggml expert active";
const RUST_EXPERT: &str = "Rust MXFP4 expert tiles active";
const RANGE_UP: &str = "Rust Nano Q8 range active k=768 lanes=1 ";
const RANGE_DOWN: &str = "Rust Nano Q8 range active k=4096 lanes=10 ";

fn log_paths(reader: impl BufRead) -> std::io::Result<Value> {
    let mut active = std::collections::BTreeSet::new();
    for line in reader.split(b'\n') {
        let line = line?;
        let line = String::from_utf8_lossy(&line);
        eprintln!("{line}");
        for marker in [
            GROUP_DOWN,
            FOLD,
            PAIR,
            PAIR5,
            PANEL_UP,
            PANEL_DOWN,
            RANGE_UP,
            RANGE_DOWN,
            GGML_EXPERT,
            RUST_EXPERT,
            "Rust Nano dot16 active",
            "Rust Nano Q8 ",
            "Rust Nano packed16",
            "QROX_RUST_EXPERT active q6_K",
            "QROX_RUST_EXPERT active q5_K",
        ] {
            if line.contains(marker) && line.contains("active") {
                active.insert(marker.trim());
            }
        }
    }
    Ok(json!(active))
}

const PROMPTS: [&str; 8] = [
    "Write an article about optical clocks. Optical clocks",
    "Explain the origin of the seasons on Earth. The seasons",
    "def merge_sorted(left, right):\n    \"\"\"Merge two sorted lists.\"\"\"\n    ",
    "Write a travel guide to northern Japan. In winter,",
    "Describe how bread rises. Yeast",
    "Explain the water cycle in detail. Evaporation",
    "Write a story about a sailor and a lighthouse. Once upon a time",
    "List the first fifty prime numbers in order. 2, 3, 5, 7,",
];

fn replies(result: &Value, n: usize) -> Result<&[Value]> {
    let rows = result
        .as_array()
        .map(Vec::as_slice)
        .unwrap_or_else(|| std::slice::from_ref(result));
    if rows.len() != n
        || rows
            .iter()
            .any(|r| r.get("error").is_some() || !r["content"].is_string())
    {
        return Err("incomplete completion batch".into());
    }
    Ok(rows)
}

#[derive(Default)]
struct Counters {
    minor: Option<u64>,
    major: Option<u64>,
    ticks: Option<u64>,
    read: Option<u64>,
}

impl Counters {
    fn parse(stat: &str, io: &str) -> Self {
        // comm in /proc/PID/stat can include spaces and parentheses. State is field 3.
        let fields: Vec<_> = stat
            .rsplit_once(')')
            .map_or("", |(_, s)| s)
            .split_whitespace()
            .collect();
        let field = |n: usize| fields.get(n - 3)?.parse::<u64>().ok();
        Self {
            minor: field(10),
            major: field(12),
            ticks: field(14).and_then(|user| user.checked_add(field(15)?)),
            read: io
                .lines()
                .find_map(|s| s.strip_prefix("read_bytes:")?.trim().parse().ok()),
        }
    }

    fn sample(pid: u32) -> Self {
        let read =
            |file| std::fs::read_to_string(format!("/proc/{pid}/{file}")).unwrap_or_default();
        Self::parse(&read("stat"), &read("io"))
    }

    fn delta(&self, before: Self, seconds: f64, hz: i64) -> Value {
        let diff = |end: Option<u64>, start: Option<u64>| end?.checked_sub(start?);
        let cores = diff(self.ticks, before.ticks)
            .filter(|_| hz > 0 && seconds > 0.)
            .map(|ticks| ticks as f64 / hz as f64 / seconds);
        json!({"mean_cpu_cores":cores, "storage_read_bytes":diff(self.read,before.read),
               "minor_faults":diff(self.minor,before.minor),"major_faults":diff(self.major,before.major)})
    }
}

#[test]
fn server_counters_exclude_children_and_missing_samples() {
    let start = Counters::parse(
        "42 (test ) name) S 4 5 6 7 8 9 10 11 12 13 14 15 16",
        "rchar: 12\nread_bytes: 4096\n",
    );
    let end = Counters::parse(
        "42 (worker) R 4 5 6 7 8 9 30 99 14 98 114 315 90",
        "read_bytes: 8192\n",
    );
    assert_eq!(
        end.delta(start, 2., 100),
        json!({"mean_cpu_cores":2.0,"storage_read_bytes":4096,"minor_faults":20,"major_faults":2})
    );
    assert!(end
        .delta(Counters::default(), 1., 100)
        .as_object()
        .unwrap()
        .values()
        .all(Value::is_null));
    assert!(Counters::default().delta(end, 1., 100)["major_faults"].is_null());
}

fn speed(port: u16, n: usize, k: u64) -> Result<Value> {
    let body = json!({"prompt":&PROMPTS[..n],"n_predict":k,"ignore_eos":true,"seed":123,"temperature":0,"cache_prompt":false,"return_tokens":true});
    let start = Instant::now();
    let result = post_json(port, "completion", body)?;
    let secs = start.elapsed().as_secs_f64();
    let rows = replies(&result, n)?;
    for r in rows {
        if r["timings"]["predicted_n"].as_u64() != Some(k)
            || r["tokens"].as_array().map(Vec::len) != Some(k as usize)
        {
            return Err("short generation, refusing throughput result".into());
        }
    }
    let mut total = 0;
    for r in rows {
        total += r["timings"]["prompt_n"]
            .as_u64()
            .ok_or("missing prompt count")?;
    }
    Ok(
        json!({"parallel":n,"generated":n as u64*k,"prompt_tokens":total,"wall_s":secs,
        "wall_tok_s":n as f64*k as f64/secs,"decode_tok_s":if n==1 {rows[0]["timings"]["predicted_per_second"].as_f64()} else {None}}),
    )
}

fn accuracy(port: u16) -> Result<usize> {
    let codes = ["836", "147", "902", "468", "350", "529", "614", "781"];
    let prompts:Vec<_>=codes.iter().enumerate().map(|(i,c)|format!("Record: cat=123 dog=456\nQuestion: dog\nAnswer: 456\nRecord: cat=789 dog=234\nQuestion: cat\nAnswer: 789\nRecord: cat={} dog={}\nQuestion: {}\nAnswer:",if i%2==0{c}else{"037"},if i%2==0{"852"}else{c},if i%2==0{"cat"}else{"dog"})).collect();
    let value = post_json(
        port,
        "completion",
        json!({"prompt":prompts,"n_predict":12,"temperature":0,"cache_prompt":false,"stop":["\n"]}),
    )?;
    Ok(replies(&value, 8)?
        .iter()
        .zip(codes)
        .filter(|(r, c)| r["content"].as_str().unwrap().trim() == *c)
        .count())
}

fn variants(round: usize, extra: Option<&'static str>) -> Vec<&'static str> {
    let mut order = vec!["base", "qrox"];
    if let Some(name) = extra {
        order.push(name);
        order.rotate_left(round % 3);
    }
    let cycle = if extra.is_some() { round / 3 } else { round };
    if cycle % 2 == 1 {
        order.reverse();
    }
    order
}

fn expert_observed(markers: &Value, ggml: bool) -> bool {
    let seen = |name: &str| {
        markers
            .as_array()
            .is_some_and(|m| m.iter().any(|v| v.as_str() == Some(name)))
    };
    seen(GGML_EXPERT) == ggml && seen(RUST_EXPERT) != ggml
}

#[test]
fn expert_comparison_requires_one_matching_backend() {
    let ggml = "qrox: Nano ggml expert active rows=8";
    let rust = "qrox: Rust MXFP4 expert tiles active isa=avx512vnni+vbmi-raw4";
    for want in [false, true] {
        assert!(!expert_observed(&json!([]), want));
        assert!(!expert_observed(
            &log_paths(format!("{ggml}\n{rust}").as_bytes()).unwrap(),
            want
        ));
        assert_eq!(
            expert_observed(&log_paths(ggml.as_bytes()).unwrap(), want),
            want
        );
        assert_ne!(
            expert_observed(&log_paths(rust.as_bytes()).unwrap(), want),
            want
        );
    }
}

fn range_observed(markers: &Value) -> bool {
    [RANGE_UP, RANGE_DOWN].iter().all(|name| {
        markers
            .as_array()
            .is_some_and(|paths| paths.iter().any(|v| v.as_str() == Some(name.trim())))
    })
}

pub(crate) fn run() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(2).collect();
    if args.len() != 5 || !matches!(args[0].as_str(), "nano" | "qwen") {
        return Err("expected --cpu-pair nano|qwen MODEL USD_PER_HOUR THREADS ROUNDS".into());
    }
    let price = args[2].parse::<f64>()?;
    let threads = args[3].parse::<usize>()?;
    let rounds = args[4].parse::<usize>()?;
    if !price.is_finite()
        || price <= 0.
        || !(1..=256).contains(&threads)
        || !(1..=99).contains(&rounds)
    {
        return Err("invalid price, threads or rounds".into());
    }
    let ranges = args[0] == "nano" && std::env::var("QROX_PROBE_QUANT_RANGE").as_deref() == Ok("1");
    let hybrid = args[0] == "nano" && std::env::var("QROX_PROBE_GGML_EXPERT").as_deref() == Ok("1");
    let panel = args[0] == "qwen" && std::env::var("QROX_PROBE_Q6_PANEL").as_deref() == Ok("1");
    let pair = if args[0] == "qwen" {
        match std::env::var("QROX_PROBE_Q6_PAIR").as_deref() {
            Ok("1") => Some("qrox-pair"),
            Ok("all") => Some("qrox-pair-all"),
            Ok("group") => Some("qrox-group-down"),
            Ok("down") => Some("qrox-pair-down"),
            Ok("fold") => Some("qrox-pair-fold"),
            _ => None,
        }
    } else {
        None
    };
    if pair.is_some() && panel {
        return Err("choose one Qwen comparison at a time".into());
    }
    let extra = match (ranges, hybrid) {
        (false, false) if pair.is_some() => pair,
        (false, false) if panel => Some("qrox-panel"),
        (true, true) => return Err("choose one Nano comparison at a time".into()),
        (true, false) => Some("qrox-range"),
        (false, true) => Some("qrox-ggml"),
        _ => None,
    };
    for round in 0..rounds {
        for variant in variants(round, extra) {
            let port = TcpListener::bind(("127.0.0.1", 0))?.local_addr()?.port();
            let range = variant == "qrox-range";
            let ggml = variant == "qrox-ggml";
            let build = if range || ggml || variant == "qrox-panel" || pair == Some(variant) {
                "qrox"
            } else {
                variant
            };
            let mut cmd = Command::new(format!("build/{build}/bin/llama-server"));
            for (key, _) in std::env::vars_os() {
                if key.to_string_lossy().starts_with("QROX_")
                    || key.to_string_lossy().starts_with("LLAMA_ARG_")
                {
                    cmd.env_remove(key);
                }
            }
            cmd.args([
                "-m",
                &args[1],
                "--host",
                "127.0.0.1",
                "--port",
                &port.to_string(),
                "-ngl",
                "0",
                "-np",
                "8",
                "-c",
                "49152",
                "-t",
                &args[3],
                "-tb",
                &args[3],
                "-fa",
                "on",
                "--cache-ram",
                "0",
                "--no-warmup",
                "--load-mode",
                "mmap",
            ])
            .stdout(std::process::Stdio::from(std::io::stderr()));
            if build == "qrox" {
                if args[0] == "nano" {
                    for key in [
                        "MMAP",
                        "HEAD",
                        "DENSE",
                        "SINGLE",
                        "WIDE",
                        "MXFP4",
                        "QUEUE",
                        "RANGES",
                        "HEAD16",
                        "BODY16",
                        "RETURN16",
                        "LANES16",
                        "STREAM_PACK",
                        "DOT16",
                    ] {
                        cmd.env(format!("QROX_NANO_{key}"), "1");
                    }
                    cmd.env("QROX_NANO_PREPARE", "0");
                    if ggml {
                        cmd.env("QROX_NANO_GGML_EXPERT", "1");
                    }
                    if range {
                        cmd.env("QROX_NANO_QUANT_RANGE", "1");
                    }
                } else {
                    cmd.env(
                        "QROX_RUST_EXPERT",
                        if variant == "qrox-group-down" {
                            "56-group-down"
                        } else if variant == "qrox-pair-down" {
                            "56-pair-down"
                        } else if variant == "qrox-pair-fold" {
                            "56-pair-fold"
                        } else if variant == "qrox-pair-all" {
                            "56-pair-all"
                        } else if variant == "qrox-pair" {
                            "56-pair"
                        } else if variant == "qrox-panel" {
                            "56-panel"
                        } else {
                            "56"
                        },
                    );
                }
            }
            eprintln!("cpu-pair model={} round={round} variant={variant}", args[0]);
            let mut server = Server(cmd.stderr(std::process::Stdio::piped()).spawn()?);
            let stderr = server.0.stderr.take().unwrap();
            let paths = std::thread::spawn(move || log_paths(BufReader::new(stderr)));
            server.ready(port, Instant::now())?;
            speed(port, 8, 16)?;
            let correct = accuracy(port)?;
            let mut results = Vec::new();
            for n in [1, 2, 4, 8] {
                let before = Counters::sample(server.0.id());
                let window = Instant::now();
                let mut row = speed(port, n, 128)?;
                let after = Counters::sample(server.0.id());
                row["server"] = after.delta(before, window.elapsed().as_secs_f64(), unsafe {
                    libc::sysconf(libc::_SC_CLK_TCK) as i64
                });
                row["usd_per_million_generated"] =
                    json!(price * 1e6 / 3600. / row["wall_tok_s"].as_f64().unwrap());
                results.push(row);
            }
            let rss = peak_rss_bytes(&server.finish()?);
            let markers = paths.join().map_err(|_| "server log reader failed")??;
            if hybrid && build == "qrox" {
                if !expert_observed(&markers, ggml) {
                    return Err(
                        format!("unexpected expert backend for {variant}: {markers}").into(),
                    );
                }
            }
            if pair == Some(variant) && !pair_observed(&markers, variant) {
                return Err(
                    "missing paired projection confirmation for selected quantization(s)".into(),
                );
            }
            if (variant == "qrox-panel" || pair == Some(variant)) && !panel_observed(&markers) {
                return Err("missing Q6 panel confirmation for gate/up or down".into());
            }
            if range && !range_observed(&markers) {
                return Err("missing Nano Q8 range confirmation for up or down".into());
            }
            println!(
                "{}",
                json!({"observed_markers":markers,"model":args[0],"arch":std::env::consts::ARCH,"variant":variant,"threads":threads,"round":round,"hourly_usd":price,"rss_bytes":rss,"correct":correct,"questions":8,"runs":results})
            );
        }
    }
    Ok(())
}

#[test]
fn refuse_incomplete_batches() {
    assert!(replies(&json!({"content":"42"}), 1).is_ok());
    assert!(replies(&json!([{"content":"ok"}]), 2).is_err());
    assert!(replies(&json!([{"error":"bad"}]), 1).is_err());
}

#[test]
fn paths_require_runtime_confirmation() {
    assert_eq!(log_paths(&b"QROX_RUST_EXPERT=56\n"[..]).unwrap(), json!([]));
    assert_eq!(
        log_paths(&b"QROX_RUST_EXPERT active q6_K\nqrox: Rust Nano dot16 active\n"[..]).unwrap(),
        json!(["QROX_RUST_EXPERT active q6_K", "Rust Nano dot16 active"])
    );
}

#[test]
fn range_trials_cover_all_orders_and_require_both_projections() {
    assert_eq!(variants(1, None), ["qrox", "base"]);
    let orders: std::collections::BTreeSet<_> =
        (0..6).map(|i| variants(i, Some("qrox-range"))).collect();
    assert_eq!(orders.len(), 6);
    for pos in 0..3 {
        let seen: std::collections::BTreeSet<_> = (0..3)
            .map(|i| variants(i, Some("qrox-range"))[pos])
            .collect();
        assert_eq!(seen.len(), 3);
    }
    let up = "qrox: Rust Nano Q8 range active k=768 lanes=1 cols=8";
    let down = "qrox: Rust Nano Q8 range active k=4096 lanes=10 cols=8";
    assert!(!range_observed(&log_paths(up.as_bytes()).unwrap()));
    assert!(range_observed(
        &log_paths(format!("{up}\n{down}").as_bytes()).unwrap()
    ));
}

fn panel_observed(markers: &Value) -> bool {
    [PANEL_UP, PANEL_DOWN].iter().all(|m| {
        markers
            .as_array()
            .is_some_and(|a| a.iter().any(|v| v.as_str() == Some(*m)))
    })
}
#[test]
fn panel_requires_both_paths() {
    assert!(!panel_observed(
        &log_paths(b"QROX_RUST_EXPERT active q6_K\nQROX_Q6_PANEL active down\n".as_slice())
            .unwrap()
    ));
    assert!(panel_observed(
        &log_paths(format!("{PANEL_UP}\n{PANEL_DOWN}").as_bytes()).unwrap()
    ));
}

fn pair_observed(markers: &Value, variant: &str) -> bool {
    let seen = |name: &str| {
        markers
            .as_array()
            .is_some_and(|a| a.iter().any(|v| v.as_str() == Some(name)))
    };
    match variant {
        "qrox-group-down" => seen(PAIR) && seen(GROUP_DOWN),
        "qrox-pair-down" => seen(PAIR) && seen(FOLD),
        "qrox-pair-fold" => seen(FOLD),
        "qrox-pair-all" => seen(PAIR) && seen(PAIR5),
        "qrox-pair" => seen(PAIR),
        _ => false,
    }
}
#[test]
fn pair_requires_execution() {
    assert!(!pair_observed(
        &log_paths(b"QROX_RUST_EXPERT=56-pair-all\n".as_slice()).unwrap(),
        "qrox-pair"
    ));
    let q6 = log_paths(PAIR.as_bytes()).unwrap();
    assert!(pair_observed(&q6, "qrox-pair"));
    assert!(!pair_observed(&q6, "qrox-pair-all"));
    assert!(!pair_observed(
        &log_paths(PAIR5.as_bytes()).unwrap(),
        "qrox-pair-all"
    ));
    assert!(pair_observed(
        &log_paths(format!("{PAIR}\n{PAIR5}").as_bytes()).unwrap(),
        "qrox-pair-all"
    ));
    let folded = log_paths(FOLD.as_bytes()).unwrap();
    assert!(pair_observed(&folded, "qrox-pair-fold"));
    assert!(!pair_observed(&folded, "qrox-pair"));
    assert!(!pair_observed(&q6, "qrox-pair-fold"));
    assert!(!pair_observed(&q6, "qrox-pair-down"));
    assert!(!pair_observed(&folded, "qrox-pair-down"));
    assert!(pair_observed(
        &log_paths(format!("{FOLD}\n{PAIR}").as_bytes()).unwrap(),
        "qrox-pair-down"
    ));
}

#[test]
fn group_requires_both_projections() {
    for marker in [GROUP_DOWN, PAIR, FOLD, "QROX_RUST_EXPERT=56-group-down"] {
        assert!(!pair_observed(
            &log_paths(marker.as_bytes()).unwrap(),
            "qrox-group-down"
        ));
    }
    assert!(pair_observed(
        &log_paths(format!("{PAIR}\n{GROUP_DOWN}").as_bytes()).unwrap(),
        "qrox-group-down"
    ));
}
