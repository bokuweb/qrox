//! Loopback SSE smoke test. No model or prompt content is logged.
use serde_json::{json, Value};
use std::{
    io::{BufRead, BufReader, Write},
    process::{Command, Stdio},
    time::Instant,
};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
#[derive(Clone, Copy, PartialEq, Eq)]
enum Arguments {
    Id,
    Pair,
    Query,
}
fn title(id: usize) -> String {
    format!("Blue lantern assembly manual revision {id}")
}

#[derive(Default)]
struct Stream {
    text: String,
    name: String,
    args: String,
    finish: String,
    ttft: Option<u128>,
    first: Option<u128>,
    visible: Option<u128>,
    tokens: u64,
    processed: Option<u64>,
    cached: Option<u64>,
    prompt_ms: Option<f64>,
    decode_tps: Option<f64>,
    draft: Option<u64>,
    accepted: Option<u64>,
    done: bool,
    called: bool,
}
impl Stream {
    fn event(&mut self, line: &str, ms: u128) -> Result<()> {
        let Some(data) = line.strip_prefix("data: ") else {
            return Ok(());
        };
        if data == "[DONE]" {
            self.done = true;
            return Ok(());
        }
        let v: Value = serde_json::from_str(data)?;
        if v.get("error").is_some() {
            return Err("server returned an error".into());
        }
        if let Some(n) = v["usage"]["completion_tokens"].as_u64() {
            self.tokens = n
        }
        let timings = &v["timings"];
        if let Some(ms) = timings["prompt_ms"].as_f64() {
            self.processed = timings["prompt_n"].as_u64();
            self.cached = timings["cache_n"].as_u64();
            self.prompt_ms = Some(ms);
            self.decode_tps = timings["predicted_per_second"].as_f64();
        }
        if let Some(total) = v["timings"]["draft_n"].as_u64() {
            self.draft = Some(total);
            self.accepted = v["timings"]["draft_n_accepted"].as_u64();
        }
        let c = &v["choices"][0];
        let d = &c["delta"];
        if let Some(f) = c["finish_reason"].as_str() {
            self.finish = f.to_owned()
        }
        // Pinned llama-server sends this on n_decoded == 1. No progress events requested.
        if d["role"] == "assistant" && v.get("prompt_progress").is_none() {
            self.ttft.get_or_insert(ms);
        }
        let text = d["content"].as_str().unwrap_or("");
        self.text.push_str(text);
        if let Some(calls) = d["tool_calls"].as_array() {
            for call in calls {
                if call["index"] != 0 {
                    return Err("unexpected additional tool call".into());
                }
                self.called = true;
                let fun = &call["function"];
                self.name.push_str(fun["name"].as_str().unwrap_or(""));
                self.args.push_str(fun["arguments"].as_str().unwrap_or(""));
            }
        }
        if !self.text.is_empty() || !self.name.is_empty() || !self.args.is_empty() {
            self.visible.get_or_insert(ms);
        }
        if self.visible.is_some()
            || d["reasoning_content"]
                .as_str()
                .is_some_and(|s| !s.is_empty())
        {
            self.first.get_or_insert(ms);
        }
        Ok(())
    }
    fn correct(&self, tool: bool, id: usize, kind: Arguments) -> bool {
        if tool {
            let (name, args) = match kind {
                Arguments::Pair => ("transfer", json!({"item_id":id,"quantity":12})),
                Arguments::Query => ("lookup", json!({"query":title(id)})),
                Arguments::Id => ("lookup", json!({"id":id})),
            };
            self.called
                && self.finish == "tool_calls"
                && self.name == name
                && serde_json::from_str::<Value>(&self.args).ok() == Some(args)
        } else {
            !self.called && self.finish == "stop" && self.text.trim() == "Hello"
        }
    }
}
fn request(port: u16, tool: bool, fixture: bool, id: usize, kind: Arguments) -> Result<Stream> {
    let prompt = if tool && kind == Arguments::Query {
        format!(r#"Call lookup with {{"query": "{}"}}"#, title(id))
    } else if tool && kind == Arguments::Pair {
        format!(r#"Call transfer with {{"item_id":{id},"quantity":12}}"#)
    } else if tool && std::env::var("QROX_PROBE_SHORT").as_deref() == Ok("1") {
        format!("Lookup {id}")
    } else if tool {
        format!("Call lookup with integer id {id}. Do not answer in prose.")
    } else {
        "Reply with exactly Hello and do not call a tool.".to_owned()
    };
    let mut body = json!({
        "messages":[{"role":"user","content":prompt}],
        "tools":[{"type":"function","function":{
            "name":"lookup","description":"Lookup item",
            "parameters":{"type":"object","properties":{"id":{"type":"integer"}},"required":["id"]}
        }}],
        "temperature":0,"seed":42,"max_tokens":512,"cache_prompt":std::env::var("QROX_PROBE_CACHE").as_deref() == Ok("1"),
        "stream":true,"stream_options":{"include_usage":true}
    });
    if kind == Arguments::Query {
        body["tools"][0]["function"] = json!({
            "name":"lookup","description":"Find a record by its exact title",
            "parameters":{"type":"object","properties":{"query":{"type":"string"}},"required":["query"]}
        });
        body["max_tokens"] = json!(160);
    } else if kind == Arguments::Pair {
        body["tools"][0]["function"] = json!({
            "name":"transfer","description":"Move inventory",
            "parameters":{"type":"object","properties":{
                "item_id":{"type":"integer"},"quantity":{"type":"integer"}
            },"required":["item_id","quantity"]}
        });
        body["max_tokens"] = json!(160);
    }
    if let Ok(position) = std::env::var("QROX_PROBE_DISTRACTOR") {
        let index = match position.as_str() {
            "first" => 0,
            "last" => 1,
            _ => return Err("QROX_PROBE_DISTRACTOR must be first or last".into()),
        };
        body["tools"].as_array_mut().unwrap().insert(index, json!({
            "type":"function","function":{
                "name":"fetch_user","description":"Read user",
                "parameters":{"type":"object","properties":{"user_id":{"type":"integer"}},"required":["user_id"]}
            }
        }));
    }
    if fixture && !tool {
        body["logit_bias"] = json!({"9":-100});
    }
    let start = Instant::now();
    let mut child = Command::new("curl")
        .args([
            "-q",
            "-fsSN",
            "--noproxy",
            "*",
            "--max-time",
            "600",
            "-H",
            "Content-Type: application/json",
            "--data-binary",
            "@-",
            &format!("http://127.0.0.1:{port}/v1/chat/completions"),
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()?;
    let result = (|| -> Result<Stream> {
        child
            .stdin
            .take()
            .unwrap()
            .write_all(body.to_string().as_bytes())?;
        let mut stream = Stream::default();
        for line in BufReader::new(child.stdout.take().unwrap()).lines() {
            stream.event(&line?, start.elapsed().as_millis())?;
        }
        if !stream.done || stream.tokens == 0 {
            return Err("incomplete stream".into());
        }
        Ok(stream)
    })();
    if result.is_err() {
        let _ = child.kill();
    }
    let status = child.wait()?;
    let stream = result?;
    if !status.success() {
        return Err("curl failed".into());
    }
    Ok(stream)
}
#[cfg(any(target_os = "linux", target_os = "macos"))]
#[path = "nano_probe/pair.rs"]
mod pair;
fn main() -> Result<()> {
    let port = std::env::var("QROX_PORT")
        .unwrap_or_else(|_| "8080".into())
        .parse()?;
    let fixture = std::env::var("QROX_NANO_FIXTURE").as_deref() == Ok("1");
    let limit: usize = std::env::var("QROX_PROBE_MAX_N")
        .unwrap_or_else(|_| "8".into())
        .parse()?;
    if !matches!(limit, 1 | 2 | 4 | 8) {
        return Err("QROX_PROBE_MAX_N must be 1, 2, 4 or 8".into());
    }
    let min: usize = std::env::var("QROX_PROBE_MIN_N")
        .unwrap_or_else(|_| "1".into())
        .parse()?;
    if !matches!(min, 1 | 2 | 4 | 8) || min > limit {
        return Err("QROX_PROBE_MIN_N must be 1, 2, 4 or 8 and <= QROX_PROBE_MAX_N".into());
    }
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    if let Some(model) = std::env::args_os().nth(1) {
        return pair::run(model, min, limit, fixture);
    }
    if !probe(port, fixture, min, limit, "external")? {
        return Err("response mismatch".into());
    }
    Ok(())
}
fn probe(port: u16, fixture: bool, min: usize, limit: usize, variant: &str) -> Result<bool> {
    let pair = std::env::var("QROX_PROBE_PAIR").as_deref() == Ok("1");
    let query = std::env::var("QROX_PROBE_QUERY").as_deref() == Ok("1");
    let kind = match (pair, query) {
        (true, true) => return Err("select either pair or query".into()),
        (true, false) => Arguments::Pair,
        (false, true) => Arguments::Query,
        _ => Arguments::Id,
    };
    if (pair || query) && (fixture || std::env::var("QROX_PROBE_SHORT").as_deref() == Ok("1")) {
        return Err("pair or query requires the real model and a full prompt".into());
    }
    let mut passed = true;
    for n in [1, 2, 4, 8]
        .into_iter()
        .filter(|n| (min..=limit).contains(n))
    {
        let mixed = std::env::var("QROX_PROBE_MIXED").as_deref() == Ok("1");
        if mixed && (n < 2 || fixture || std::env::var("QROX_PROBE_SEQUENCE").as_deref() != Ok("1"))
        {
            return Err("mixed mode requires a real sequence probe and at least two slots".into());
        }
        for tool in [false, true] {
            if mixed && !tool {
                continue;
            }
            let calls = |slot: usize| tool && (!mixed || slot % 2 == 0);
            let start = Instant::now();
            let sequence = tool && std::env::var("QROX_PROBE_SEQUENCE").as_deref() == Ok("1");
            // Keep the serial case identical. Catch arguments leaking between slots.
            let id = |slot: usize| {
                if query {
                    71234 + slot
                } else if pair {
                    83421 + slot
                } else if sequence {
                    7 + slot * 11
                } else {
                    7
                }
            };
            let jobs: Vec<_> = (0..n)
                .map(|slot| {
                    let expected = id(slot);
                    let call = calls(slot);
                    std::thread::spawn(move || request(port, call, fixture, expected, kind))
                })
                .collect();
            let rows = jobs
                .into_iter()
                .map(|j| j.join().unwrap())
                .collect::<Vec<_>>()
                .into_iter()
                .collect::<Result<Vec<_>>>()?;
            let elapsed = start.elapsed().as_secs_f64();
            let correct = rows
                .iter()
                .enumerate()
                .filter(|(slot, s)| s.correct(calls(*slot), id(*slot), kind))
                .count();
            passed &= correct == n;
            let min_accepted = if pair || query { 13 } else { 5 };
            if sequence
                && variant == "qrox"
                && rows
                    .iter()
                    .enumerate()
                    .any(|(i, s)| calls(i) && s.accepted.unwrap_or(0) < min_accepted)
            {
                eprintln!(
                    "expected at least {min_accepted} accepted tool tokens per request at n={n}"
                );
                passed = false;
            }
            println!(
                "{}",
                json!({
                    "server":variant,"fixture":fixture,"n":n,"tool":tool,"mixed":mixed,"correct":correct,
                    "pair":pair,"query":query,"short_tool":tool && std::env::var("QROX_PROBE_SHORT").as_deref() == Ok("1"),
                    "ttft_ms":rows.iter().map(|s|s.ttft).collect::<Vec<_>>(),
                    "prompt_n":rows.iter().map(|s|s.processed).collect::<Vec<_>>(),
                    "cache_n":rows.iter().map(|s|s.cached).collect::<Vec<_>>(),
                    "prompt_ms":rows.iter().map(|s|s.prompt_ms).collect::<Vec<_>>(),
                    "decode_tok_s":rows.iter().map(|s|s.decode_tps).collect::<Vec<_>>(),
                    "draft_n":rows.iter().map(|s|s.draft).collect::<Vec<_>>(),
                    "draft_n_accepted":rows.iter().map(|s|s.accepted).collect::<Vec<_>>(),
                    "completion_tokens":rows.iter().map(|s|s.tokens).collect::<Vec<_>>(),
                    "first_delta_ms":rows.iter().map(|s|s.first).collect::<Vec<_>>(),
                    "visible_ms":rows.iter().map(|s|s.visible).collect::<Vec<_>>(),
                    "seconds":elapsed,
                    "aggregate_tok_s":rows.iter().map(|s|s.tokens).sum::<u64>() as f64/elapsed
                })
            );
        }
    }
    Ok(passed)
}
#[test]
fn split_arguments_and_reasoning() -> Result<()> {
    let mut s = Stream::default();
    for (i, d) in [
        json!({"role":"assistant"}),
        json!({"reasoning_content":"think"}),
        json!({"tool_calls":[{"index":0,"function":{"name":"lookup","arguments":"{"}}]}),
        json!({"tool_calls":[{"index":0,"function":{"arguments":"\"id\":7}"}}]}),
    ]
    .into_iter()
    .enumerate()
    {
        s.event(
            &format!("data: {}", json!({"choices":[{"delta":d}]})),
            i as u128,
        )?;
    }
    s.event(
        r#"data: {"choices":[],"timings":{"prompt_n":17,"cache_n":61,"prompt_ms":25,"predicted_per_second":14.5,"draft_n":8,"draft_n_accepted":5}}"#,
        4,
    )?;
    assert_eq!((s.processed, s.cached), (Some(17), Some(61)));
    assert_eq!((s.prompt_ms, s.decode_tps), (Some(25.), Some(14.5)));
    assert_eq!((s.draft, s.accepted), (Some(8), Some(5)));
    assert_eq!(s.ttft, Some(0));
    assert_eq!((s.first, s.visible), (Some(1), Some(2)));
    s.finish = "tool_calls".into();
    assert!(s.correct(true, 7, Arguments::Id));
    assert!(!s.correct(true, 18, Arguments::Id));
    s.name = "transfer".into();
    s.args = r#"{"quantity":12,"item_id":83421}"#.into();
    assert!(s.correct(true, 83421, Arguments::Pair));
    assert!(!s.correct(true, 83422, Arguments::Pair));
    s.args = r#"{"item_id":83421,"quantity":13}"#.into();
    assert!(!s.correct(true, 83421, Arguments::Pair));
    s.name = "lookup".into();
    s.args = r#"{"query":"Blue lantern assembly manual revision 71234"}"#.into();
    assert!(s.correct(true, 71234, Arguments::Query));
    assert!(!s.correct(true, 71235, Arguments::Query));
    s.args = "{}".into();
    assert!(!s.correct(true, 7, Arguments::Id));
    assert!(!s.correct(false, 7, Arguments::Id));
    Ok(())
}

/// Run against the fixed lookup fixture with COPY=15, CONSENSUS=sequence
/// and NANO_REPLAY=1. The fixture always generates 7, even when asked for 8.
#[test]
#[ignore = "requires a running Nano fixture with two tool declarations and replay"]
fn resume_after_integer_correction() -> Result<()> {
    assert_eq!(std::env::var("QROX_NANO_FIXTURE").as_deref(), Ok("1"));
    assert_eq!(std::env::var("QROX_PROBE_SHORT").as_deref(), Ok("1"));
    assert!(matches!(
        std::env::var("QROX_PROBE_DISTRACTOR").as_deref(),
        Ok("first" | "last")
    ));
    let port = std::env::var("QROX_PORT")?.parse()?;
    for (id, drafted, accepted) in [(7, 6, 6), (8, 7, 5), (7, 6, 6)] {
        let result = request(port, true, true, id, Arguments::Id)?;
        assert!(result.correct(true, 7, Arguments::Id));
        assert_eq!(result.draft, Some(drafted));
        assert_eq!(result.accepted, Some(accepted));
    }
    assert!(request(port, false, true, 7, Arguments::Id)?.correct(false, 7, Arguments::Id));
    Ok(())
}
