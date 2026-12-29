//! Read QROX_TRACE=types stderr. Width is the dense input count, not server slots.
use std::{
    collections::BTreeMap,
    io::{self, BufRead},
};

#[derive(Default)]
struct Graph {
    width: String,
    us: u64,
    up: u64,
    projections: u64,
    cpu: Option<u64>,
    down: u64,
    dense: u64,
    head: u64,
    read: Option<u64>,
}
fn parse(reader: impl BufRead) -> io::Result<BTreeMap<String, Vec<Graph>>> {
    let mut groups = BTreeMap::<String, Vec<Graph>>::new();
    let mut current = None;
    let invalid = || io::Error::new(io::ErrorKind::InvalidData, "malformed or interrupted graph");
    for line in reader.lines() {
        let line = line?;
        let mut fields = line.split_ascii_whitespace();
        let kind = fields.next();
        if kind == Some("QROX_GRAPH_BEGIN") {
            if current.replace(Graph::default()).is_some() {
                return Err(invalid());
            }
            continue;
        }
        let Some(g) = current.as_mut() else { continue };
        match kind {
            Some("QROX_GRAPH_END") => {
                let graph = current.take().unwrap();
                if !graph.width.is_empty() && graph.us > 0 {
                    let key = format!("{} {}", graph.projections, graph.width);
                    groups.entry(key).or_default().push(graph);
                }
            }
            Some("QROX_IO") => {
                let scale = match (fields.next(), fields.next()) {
                    (Some("pageins"), Some("bytes")) => 1,
                    // Linux task_io_get_inblock reports read_bytes >> 9.
                    (Some("majflt"), Some("inblock")) => 512,
                    _ => return Err(invalid()),
                };
                let number = |s: &str| s.parse::<u64>().map_err(|_| invalid());
                number(fields.next().ok_or_else(invalid)?)?;
                let bytes = number(fields.next().ok_or_else(invalid)?)?
                    .checked_mul(scale)
                    .ok_or_else(invalid)?;
                if g.read.replace(bytes).is_some() || fields.next().is_some() {
                    return Err(invalid());
                }
            }
            Some("QROX_CPU_US") => {
                let us = fields
                    .next()
                    .and_then(|s| s.parse().ok())
                    .ok_or_else(invalid)?;
                if g.cpu.replace(us).is_some() || fields.next().is_some() {
                    return Err(invalid());
                }
            }
            Some("QROX_OP") => {
                let name = fields.next().ok_or_else(invalid)?;
                let calls = fields
                    .next()
                    .and_then(|s| s.parse::<u64>().ok())
                    .ok_or_else(invalid)?;
                let us = fields
                    .next()
                    .and_then(|s| s.parse::<u64>().ok())
                    .ok_or_else(invalid)?;
                g.us += us;
                match name {
                    "EXPERT_GATE_UP_mxfp4" => {
                        g.up += us;
                        g.projections += calls;
                    }
                    "EXPERT_DOWN_mxfp4" => g.down += us,
                    _ if name.starts_with("Q8_OUTPUT_") => g.head += us,
                    _ => {
                        if let Some(width) = name.strip_prefix("Q8_OTHER_") {
                            if !g.width.is_empty() && g.width != width {
                                g.width = "mixed".into()
                            } else {
                                g.width = width.into()
                            }
                            g.dense += us;
                        }
                    }
                }
            }
            _ => {}
        }
    }
    if current.is_some() || groups.is_empty() {
        return Err(invalid());
    }
    Ok(groups)
}
fn main() -> io::Result<()> {
    println!("up_calls width graphs mean_ms up_pct down_pct dense_pct head_pct read_MiB_per_graph expert_only_ceiling cpu_cores");
    for (width, rows) in parse(io::stdin().lock())? {
        let sum = |f: fn(&Graph) -> u64| rows.iter().map(f).sum::<u64>() as f64;
        let n = rows.len();
        let total = sum(|g| g.us);
        let pct = |f: fn(&Graph) -> u64| 100. * sum(f) / total;
        let read = if rows.iter().all(|g| g.read.is_some()) {
            format!("{:.1}", sum(|g| g.read.unwrap()) / 1048576. / n as f64)
        } else {
            "unknown".into()
        };
        let cores = if rows.iter().all(|g| g.cpu.is_some()) {
            format!("{:.2}", sum(|g| g.cpu.unwrap()) / total)
        } else {
            "unknown".into()
        };
        let ceiling = total / (total - sum(|g| g.up + g.down));
        println!(
            "{width} {n} {:.1} {:.1} {:.1} {:.1} {:.1} {read} {ceiling:.2} {cores}",
            total / 1000. / n as f64,
            pct(|g| g.up),
            pct(|g| g.down),
            pct(|g| g.dense),
            pct(|g| g.head)
        );
    }
    Ok(())
}
#[test]
fn counts_dense_width_and_rejects_truncation() {
    let trace="QROX_GRAPH_BEGIN\nQROX_OP Q8_OUTPUT_B1 1 7\nQROX_OP Q8_OTHER_B7_PLUS 384 21\nQROX_IO pageins bytes 3 4096\nQROX_GRAPH_END\n";
    let groups = parse(trace.as_bytes()).unwrap();
    let g = &groups["0 B7_PLUS"][0];
    assert_eq!((g.us, g.head, g.dense, g.read), (28, 7, 21, Some(4096)));
    assert!(parse(trace.split("QROX_GRAPH_END").next().unwrap().as_bytes()).is_err());
}

#[test]
fn separate_draft_and_target_and_normalize_linux_io() {
    let graph = |n, io| {
        format!("QROX_GRAPH_BEGIN\nQROX_OP Q8_OTHER_B1 1 15\nQROX_OP EXPERT_GATE_UP_mxfp4 {n} 28\nQROX_IO {io}\nQROX_CPU_US 99\nQROX_GRAPH_END\n")
    };
    let draft = graph(1, "majflt inblock 1 2");
    let target = graph(28, "majflt inblock 2 4096");
    let groups = parse(format!("{draft}{target}").as_bytes()).unwrap();
    assert_eq!(groups["1 B1"][0].read, Some(1024));
    assert_eq!(groups["28 B1"][0].read, Some(2097152));
    assert_eq!(groups["28 B1"][0].cpu, Some(99));
    for bad in [
        "majflt bytes 1 2",
        "majflt inblock 0 18446744073709551615",
        "pageins bytes 1",
    ] {
        assert!(parse(graph(28, bad).as_bytes()).is_err());
    }
}
