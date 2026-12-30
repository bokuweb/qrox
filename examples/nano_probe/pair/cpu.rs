//! Same fixed-length workloads on both CPU servers. Separate short accuracy probe.
use super::{json, peak_rss_bytes, post_json, Command, Instant, Result, Server, TcpListener};
use serde_json::Value;
use std::io::{BufRead, BufReader};

const RANGE_UP: &str = "Rust Nano Q8 range active k=768 lanes=1 ";
const RANGE_DOWN: &str = "Rust Nano Q8 range active k=4096 lanes=10 ";

fn log_paths(reader: impl BufRead) -> std::io::Result<Value> {
    let mut active = std::collections::BTreeSet::new();
    for line in reader.split(b'\n') {
        let line = line?;
        let line = String::from_utf8_lossy(&line);
        eprintln!("{line}");
        for marker in [
            RANGE_UP,
            RANGE_DOWN,
            "Rust MXFP4 expert tiles active",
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

fn variants(round: usize, ranges: bool) -> Vec<&'static str> {
    let mut order = vec!["base", "qrox"];
    if ranges {
        order.push("qrox-range");
        order.rotate_left(round % 3);
    }
    let cycle = if ranges { round / 3 } else { round };
    if cycle % 2 == 1 {
        order.reverse();
    }
    order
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
    for round in 0..rounds {
        for variant in variants(round, ranges) {
            let port = TcpListener::bind(("127.0.0.1", 0))?.local_addr()?.port();
            let range = variant == "qrox-range";
            let build = if range { "qrox" } else { variant };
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
                    if range {
                        cmd.env("QROX_NANO_QUANT_RANGE", "1");
                    }
                } else {
                    cmd.env("QROX_RUST_EXPERT", "56");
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
                let mut row = speed(port, n, 128)?;
                row["usd_per_million_generated"] =
                    json!(price * 1e6 / 3600. / row["wall_tok_s"].as_f64().unwrap());
                results.push(row);
            }
            let rss = peak_rss_bytes(&server.finish()?);
            let markers = paths.join().map_err(|_| "server log reader failed")??;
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
    assert_eq!(variants(1, false), ["qrox", "base"]);
    let orders: std::collections::BTreeSet<_> = (0..6).map(|i| variants(i, true)).collect();
    assert_eq!(orders.len(), 6);
    for pos in 0..3 {
        let seen: std::collections::BTreeSet<_> = (0..3).map(|i| variants(i, true)[pos]).collect();
        assert_eq!(seen.len(), 3);
    }
    let up = "qrox: Rust Nano Q8 range active k=768 lanes=1 cols=8";
    let down = "qrox: Rust Nano Q8 range active k=4096 lanes=10 cols=8";
    assert!(!range_observed(&log_paths(up.as_bytes()).unwrap()));
    assert!(range_observed(
        &log_paths(format!("{up}\n{down}").as_bytes()).unwrap()
    ));
}
