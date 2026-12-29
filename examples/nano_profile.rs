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
                    groups.entry(graph.width.clone()).or_default().push(graph);
                }
            }
            Some("QROX_IO") => {
                g.read = Some(
                    fields
                        .next_back()
                        .and_then(|s| s.parse().ok())
                        .ok_or_else(invalid)?,
                );
            }
            Some("QROX_OP") => {
                let name = fields.next().ok_or_else(invalid)?;
                let us = fields
                    .nth(1)
                    .and_then(|s| s.parse::<u64>().ok())
                    .ok_or_else(invalid)?;
                g.us += us;
                match name {
                    "EXPERT_GATE_UP_mxfp4" => g.up += us,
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
    println!("width graphs mean_ms up_pct down_pct dense_pct head_pct read_MiB_per_graph expert_only_ceiling");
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
        let ceiling = total / (total - sum(|g| g.up + g.down));
        println!(
            "{width} {n} {:.1} {:.1} {:.1} {:.1} {:.1} {read} {ceiling:.2}",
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
    let g = &groups["B7_PLUS"][0];
    assert_eq!((g.us, g.head, g.dense, g.read), (28, 7, 21, Some(4096)));
    assert!(parse(trace.split("QROX_GRAPH_END").next().unwrap().as_bytes()).is_err());
}
