//! Read QROX_TRACE=types stderr. Width is the dense input count, not server slots.
#[path = "nano_profile/pages.rs"]
mod pages;
use std::{
    collections::BTreeMap,
    io::{self, BufRead},
};

#[derive(Default)]
struct Graph {
    ops: Vec<(String, u64, u64)>,
    width: String,
    us: u64,
    up: u64,
    projections: u64,
    unique: u64,
    cpu: Option<u64>,
    down: u64,
    dense: u64,
    head: u64,
    head_width: Option<i64>,
    read: Option<u64>,
}
fn parse(reader: impl BufRead) -> io::Result<BTreeMap<String, Vec<Graph>>> {
    parse_phase(reader, None)
}

// Queue records precede the timing summary. In a synchronized batch, skip
// complete prefill graphs only. A partial graph cannot be charged to decode.
fn parse_phase(
    reader: impl BufRead,
    prompt: Option<u64>,
) -> io::Result<BTreeMap<String, Vec<Graph>>> {
    parse_with_reuse(reader, prompt, false)
}

fn parse_with_reuse(
    reader: impl BufRead,
    prompt: Option<u64>,
    reuse: bool,
) -> io::Result<BTreeMap<String, Vec<Graph>>> {
    parse_graphs(reader, prompt, reuse, false)
}

fn parse_graphs(
    reader: impl BufRead,
    mut prompt: Option<u64>,
    reuse: bool,
    record_ops: bool,
) -> io::Result<BTreeMap<String, Vec<Graph>>> {
    let mut width = None;
    let mut layers = 0;
    let mut pending = None;
    let mut unique = 0;
    let mut groups = BTreeMap::<String, Vec<Graph>>::new();
    let mut current = None;
    let invalid = || io::Error::new(io::ErrorKind::InvalidData, "malformed or interrupted graph");
    for line in reader.lines() {
        let line = line?;
        let mut fields = line.split_ascii_whitespace();
        let kind = fields.next();
        if reuse {
            if let Some(route) = layer_routes(&line)? {
                if pending.replace(route).is_some() {
                    return Err(invalid());
                }
                continue;
            }
        }
        if prompt.is_some() && kind == Some("QROX_NANO_QUEUE") && fields.next() == Some("4096") {
            let n = fields
                .next()
                .and_then(|s| s.parse::<u64>().ok())
                .ok_or_else(invalid)?;
            if n == 0 || width.replace(n).is_some_and(|prev| prev != n) || layers == 28 {
                return Err(invalid());
            }
            if reuse {
                let (columns, count) = pending.take().ok_or_else(invalid)?;
                if columns != n {
                    return Err(invalid());
                }
                unique += count;
            }
            layers += 1;
            continue;
        }
        if kind == Some("QROX_GRAPH_BEGIN") {
            if current.replace(Graph::default()).is_some() {
                return Err(invalid());
            }
            continue;
        }
        let Some(g) = current.as_mut() else { continue };
        match kind {
            Some("QROX_GRAPH_END") => {
                let mut graph = current.take().unwrap();
                if let Some(left) = prompt.as_mut() {
                    let n = width.take().ok_or_else(invalid)?;
                    if layers != 28 || graph.projections != layers || graph.us == 0 {
                        return Err(invalid());
                    }
                    if pending.is_some() {
                        return Err(invalid());
                    }
                    graph.unique = std::mem::take(&mut unique);
                    layers = 0;
                    if *left > 0 {
                        *left = left.checked_sub(n).ok_or_else(invalid)?;
                        continue;
                    }
                    graph.width = n.to_string();
                }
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
            Some("QROX_NANO_HEAD_WIDTH") => {
                let width = fields
                    .next()
                    .and_then(|w| w.parse::<i64>().ok())
                    .ok_or_else(invalid)?;
                if width < -1
                    || width == 0
                    || fields.next().is_some()
                    || g.head_width.replace(width).is_some()
                {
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
                g.us = g.us.checked_add(us).ok_or_else(invalid)?;
                if record_ops && prompt == Some(0) {
                    g.ops.push((name.into(), calls, us));
                }
                match name {
                    "EXPERT_GATE_UP_mxfp4" => {
                        g.up += us;
                        g.projections += calls;
                    }
                    "EXPERT_DOWN_mxfp4" => g.down += us,
                    _ if name.starts_with("Q8_OUTPUT_") => g.head += us,
                    _ => {
                        if let Some(width) = name.strip_prefix("Q8_OTHER_") {
                            let width = width.split('@').next().unwrap();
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
    if pending.is_some() || current.is_some() || groups.is_empty() || width.is_some() {
        return Err(invalid());
    }
    Ok(groups)
}
// Workers can report either side of QROX_GRAPH_END. Aggregate independently
// of thread zero's graph records and weight each sample by worker wall time.
#[derive(Default, Debug, PartialEq)]
struct Wait {
    samples: u64,
    up: u128,
    down: u128,
    other: u128,
    elapsed: u128,
    phases: Option<[u128; 3]>,
}
fn waits(reader: impl BufRead) -> io::Result<BTreeMap<(u64, u64), Wait>> {
    let invalid = || io::Error::new(io::ErrorKind::InvalidData, "invalid QROX_WAIT");
    let mut groups = BTreeMap::<_, Wait>::new();
    for line in reader.lines() {
        let line = line?;
        let mut fields = line.split_ascii_whitespace();
        if fields.next() != Some("QROX_WAIT") {
            continue;
        }
        let mut next = || {
            fields
                .next()
                .and_then(|x| x.parse::<u64>().ok())
                .ok_or_else(invalid)
        };
        let (_worker, width, routed) = (next()?, next()?, next()?);
        let (up, down, other, elapsed) = (
            next()? as u128,
            next()? as u128,
            next()? as u128,
            next()? as u128,
        );
        let phases = if fields.clone().next().is_some() {
            let mut phase = || {
                fields
                    .next()
                    .and_then(|x| x.parse::<u64>().ok())
                    .map(u128::from)
                    .ok_or_else(invalid)
            };
            Some([phase()?, phase()?, phase()?])
        } else {
            None
        };
        if fields.next().is_some()
            || width == 0
            || routed == 0
            || elapsed == 0
            || up + down + other + phases.unwrap_or_default().iter().sum::<u128>() > elapsed
        {
            return Err(invalid());
        }
        let row = groups.entry((routed, width)).or_default();
        row.phases = match (row.samples, row.phases, phases) {
            (0, _, p) => p,
            (_, Some(a), Some(b)) => Some(std::array::from_fn(|i| a[i] + b[i])),
            _ => None,
        };
        row.samples += 1;
        row.up += up;
        row.down += down;
        row.other += other;
        row.elapsed += elapsed;
    }
    if groups.is_empty() {
        return Err(invalid());
    }
    Ok(groups)
}

#[test]
fn combines_worker_times_outside_graph_markers() {
    let log=b"QROX_WAIT 0 1 56 15 3 2 50\nQROX_GRAPH_END\nQROX_WAIT 1 1 56 3 0 7 100\nQROX_WAIT 0 8 56 2 1 1 8\n";
    let rows = waits(&log[..]).unwrap();
    assert_eq!(rows.len(), 2);
    assert_eq!(
        rows[&(56, 1)],
        Wait {
            samples: 2,
            up: 18,
            down: 3,
            other: 9,
            elapsed: 150,
            phases: None
        }
    );
    for bad in [
        "",
        "QROX_WAIT 0 1 56 8 0 1 8",
        "QROX_WAIT 0 1 56 0 0 0",
        "QROX_WAIT 0 1 56 0 0 0 1 extra",
        "QROX_WAIT 0 1 56 0 0 0 1 0 1",
        "QROX_WAIT 0 1 56 1 1 1 5 1 1 1",
    ] {
        assert!(waits(bad.as_bytes()).is_err());
    }
}

#[test]
fn separates_hint_time_from_projection_chunks() {
    let log = b"QROX_WAIT 0 1 56 1 2 3 15 2 3 4\nQROX_WAIT 1 1 56 0 1 0 10 1 4 2\n";
    assert_eq!(waits(&log[..]).unwrap()[&(56, 1)].phases, Some([3, 7, 6]));
    let mixed = [log.as_slice(), b"QROX_WAIT 0 1 56 0 0 0 8\n"].concat();
    assert_eq!(waits(&mixed[..]).unwrap()[&(56, 1)].phases, None);
}

// Count routed inputs, not experts or requests. Narrow graphs are omitted.
// Each UP expert occurs at most once per token. Count logical passes
// over its weights, independently of cache hits and OS page residency.
fn layer_routes(line: &str) -> io::Result<Option<(u64, u64)>> {
    let mut fields = line.split_ascii_whitespace();
    let kind = fields.next();
    if !matches!(kind, Some("QROX_NANO_ROUTES" | "QROX_NANO_UNIQUE")) {
        return Ok(None);
    }
    let invalid = || io::Error::new(io::ErrorKind::InvalidData, "invalid Nano layer");
    let (n, distinct, total) = if kind == Some("QROX_NANO_ROUTES") {
        let rows = routes(line.as_bytes())?;
        let (&n, &bins) = rows.first_key_value().ok_or_else(invalid)?;
        let [total, distinct, _, _] = passes(bins);
        (n as u64, distinct, total)
    } else {
        let mut number = || {
            fields
                .next()
                .and_then(|v| v.parse::<u64>().ok())
                .ok_or_else(invalid)
        };
        let row = (number()?, number()?, number()?);
        if row.0 <= 8 || fields.next().is_some() {
            return Err(invalid());
        }
        row
    };
    if n.checked_mul(10) != Some(total) || !(10..=total.min(512)).contains(&distinct) {
        return Err(invalid());
    }
    Ok(Some((n, distinct)))
}

// The server may evaluate several recurrent graphs in one decode call.
// Account for each layer independently, even when two graphs have equal width.
#[derive(Debug, Default)]
struct Step {
    padding: u64,
    widths: Vec<u64>,
    experts: u64,
    decode_us: u64,
}

fn steps(reader: impl BufRead) -> io::Result<Vec<Step>> {
    let invalid = || io::Error::new(io::ErrorKind::InvalidData, "incomplete Nano step trace");
    let mut rows = Vec::new();
    let mut step = Step::default();
    let mut layers = 0;
    for line in reader.lines() {
        let line = line?;
        if let Some((_, info)) = line.split_once("QROX_NANO_RAGGED ") {
            let mut fields = info.split_ascii_whitespace();
            let mut next = || fields.next()?.parse::<u64>().ok();
            let real = next().ok_or_else(invalid)?;
            let slots = next().ok_or_else(invalid)?;
            let width = next().ok_or_else(invalid)?;
            if fields.next().is_some()
                || !(2..=8).contains(&slots)
                || !(2..=32).contains(&width)
                || !(slots + width - 1..slots * width).contains(&real)
                || slots * width > 4 * real
            {
                return Err(invalid());
            }
            step.padding = step
                .padding
                .checked_add(slots * width - real)
                .ok_or_else(invalid)?;
        } else if let Some((n, count)) = layer_routes(&line)? {
            if layers == 0 {
                step.widths.push(n);
            } else if step.widths.last() != Some(&n) {
                return Err(invalid());
            }
            layers = (layers + 1) % 28;
            step.experts += count;
        } else if let Some((_, info)) = line.split_once("QROX_NANO_STEP ") {
            let mut fields = info.split_ascii_whitespace();
            let mut number =
                |prefix: &str| fields.next()?.strip_prefix(prefix)?.parse::<u64>().ok();
            let tokens = number("tokens=").ok_or_else(invalid)?;
            step.decode_us = number("decode_us=").ok_or_else(invalid)?;
            if tokens == 0
                || layers != 0
                || step
                    .widths
                    .iter()
                    .try_fold(0u64, |sum, &n| sum.checked_add(n))
                    != Some(tokens)
            {
                return Err(invalid());
            }
            rows.push(std::mem::take(&mut step));
        }
    }
    if rows.is_empty() || !step.widths.is_empty() || step.padding != 0 {
        return Err(invalid());
    }
    Ok(rows)
}

// One logical pass over the Nano MXFP4 GGUF weights. This proxy does
// not model cache hits, conditional execution, or multiple tile reads.
#[derive(Default)]
struct DecodeWeights {
    steps: usize,
    graphs: usize,
    columns: u128,
    experts: u128,
    decode_us: u128,
}

impl DecodeWeights {
    fn q8_bytes(&self) -> u128 {
        self.graphs as u128 * 129_564_672 * 34
    }

    fn expert_bytes(&self) -> u128 {
        self.experts * (2 * 4096 * 768 / 32 * 17)
    }
}

// Older captures lack step markers. Count complete graphs after the
// prompt and charge rejected draft columns to the useful output.
fn verification_budget(
    reader: impl BufRead,
    mut prompt: u128,
    useful: u128,
) -> io::Result<DecodeWeights> {
    let invalid = || {
        io::Error::new(
            io::ErrorKind::InvalidData,
            "expected complete Nano graphs and valid prompt / useful column counts",
        )
    };
    let mut d = DecodeWeights::default();
    let mut queued = Vec::new();
    let mut decoded = Vec::new();
    let mut width = 0;
    let mut layers = 0;
    for line in reader.lines() {
        let line = line?;
        if let Some(row) = line.strip_prefix("QROX_NANO_QUEUE 4096 ") {
            let w = row
                .split_ascii_whitespace()
                .next()
                .and_then(|s| s.parse::<u64>().ok())
                .ok_or_else(invalid)?;
            queued.push(w);
        }
        let Some((n, distinct)) = layer_routes(&line)? else {
            continue;
        };
        if layers == 0 {
            width = u128::from(n);
        } else if width != u128::from(n) {
            return Err(invalid());
        }
        if prompt == 0 {
            decoded.push(n);
            d.experts += u128::from(distinct);
        }
        layers = (layers + 1) % 28;
        if layers == 0 {
            if prompt > 0 {
                prompt = prompt.checked_sub(width).ok_or_else(invalid)?;
            } else {
                d.graphs += 1;
                d.columns += width;
            }
        }
    }
    if layers != 0 || prompt != 0 || useful == 0 || useful > d.columns {
        return Err(invalid());
    }
    // Some early servers only emitted ROUTES for widths <= 8. Compare
    // the decode suffix to the independent queue log when available.
    if !queued.is_empty() && !queued.ends_with(&decoded) {
        return Err(invalid());
    }
    Ok(d)
}

#[test]
fn variable_verification_widths_charge_rejections() {
    let small = "QROX_NANO_ROUTES 2 4 8 0 0 0 0 0 0\n".repeat(28);
    let wide = "QROX_NANO_UNIQUE 14 60 140\n".repeat(28);
    let trace = format!("{small}{wide}{small}");
    let queue =
        "QROX_NANO_QUEUE 4096 14 100\n".repeat(28) + &"QROX_NANO_QUEUE 4096 2 40\n".repeat(28);
    let checked = format!("{queue}{trace}");
    let d = verification_budget(checked.as_bytes(), 2, 15).unwrap();
    assert!(verification_budget(checked.replace("4096 14", "4096 13").as_bytes(), 2, 15).is_err());
    assert_eq!((d.graphs, d.columns, d.experts), (2, 16, 72 * 28));
    for (prompt, useful) in [(1, 1), (3, 1), (2, 17), (2, 0), (19, 1)] {
        assert!(verification_budget(trace.as_bytes(), prompt, useful).is_err());
    }
    for input in [&trace, &small] {
        let (_, truncated) = input.split_once('\n').unwrap();
        assert!(verification_budget(truncated.as_bytes(), 0, 1).is_err());
    }
}

// One MXFP4 weight pass per distinct expert, one Q8 pass per graph.
// The input must contain only ordinary decode graphs of the requested width.
fn route_budget(reader: impl BufRead, width: usize) -> io::Result<(DecodeWeights, u64)> {
    let invalid = || {
        io::Error::new(
            io::ErrorKind::InvalidData,
            "expected complete fixed-width Nano decode graphs",
        )
    };
    let mut d = DecodeWeights::default();
    let mut layers = 0usize;
    let mut packed = 0u64;
    for line in reader.lines() {
        let line = line?;
        if let Some((n, distinct)) = layer_routes(&line)? {
            if n != width as u64 || !(1..=8).contains(&width) {
                return Err(invalid());
            }
            let bins = routes(line.as_bytes())?[&width];
            for (i, count) in bins.into_iter().enumerate() {
                packed += count * (((i + 1) / 4) * 4) as u64;
            }
            d.experts += u128::from(distinct);
            layers += 1;
        }
    }
    if layers == 0 || layers % 28 != 0 {
        return Err(invalid());
    }
    d.graphs = layers / 28;
    d.columns = d.graphs as u128 * width as u128;
    Ok((d, packed))
}

#[test]
fn fixed_route_budget() {
    let line = "QROX_NANO_ROUTES 8 17 11 2 4 1 1 0 1\n";
    let trace = line.repeat(28);
    let (d, packed) = route_budget(trace.as_bytes(), 8).unwrap();
    assert_eq!(
        (d.graphs, d.columns, d.experts, packed),
        (1, 8, 37 * 28, 32 * 28)
    );
    assert!(route_budget(line.as_bytes(), 8).is_err());
    assert!(route_budget(trace.as_bytes(), 1).is_err());
    assert!(route_budget(&b""[..], 1).is_err());
}

fn decode_weights(rows: &[Step], mut prompt: u64) -> io::Result<DecodeWeights> {
    let mut result = DecodeWeights::default();
    for row in rows {
        let columns = row.widths.iter().sum::<u64>();
        if prompt > 0 {
            prompt = prompt.checked_sub(columns).ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "prompt ends inside a decode step",
                )
            })?;
            continue;
        }
        result.steps += 1;
        result.graphs += row.widths.len();
        result.columns += u128::from(columns);
        result.experts += u128::from(row.experts);
        result.decode_us += u128::from(row.decode_us);
    }
    if result.steps == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "no decode steps after prompt",
        ));
    }
    Ok(result)
}

#[test]
fn decode_weights_respects_complete_prompt_steps() {
    let rows = [
        Step {
            padding: 0,
            widths: vec![1, 2],
            experts: 710,
            decode_us: 10,
        },
        Step {
            padding: 0,
            widths: vec![3],
            experts: 600,
            decode_us: 20,
        },
        Step {
            padding: 0,
            widths: vec![2, 4],
            experts: 1000,
            decode_us: 30,
        },
    ];
    let d = decode_weights(&rows, 6).unwrap();
    assert_eq!(
        (d.steps, d.graphs, d.columns, d.experts, d.decode_us),
        (1, 2, 6, 1000, 30)
    );
    assert_eq!(d.q8_bytes(), 2 * 129_564_672 * 34);
    assert_eq!(d.expert_bytes(), 3_342_336_000);
    assert_eq!(decode_weights(&rows, 0).unwrap().graphs, 5);
    for prompt in [1, 4, 12, 13] {
        assert!(decode_weights(&rows, prompt).is_err());
    }
}

#[test]
fn step_trace_counts_graphs_and_requires_complete_layers() {
    let short = "QROX_NANO_ROUTES 2 4 8 0 0 0 0 0 0\n".repeat(28);
    let long = "QROX_NANO_UNIQUE 14 60 140\n".repeat(28);
    let end = "I srv update_slots: QROX_NANO_STEP tokens=16 decode_us=4321 post_us=8\n";
    let full = format!("{short}{long}{end}");
    let rows = steps(full.repeat(2).as_bytes()).unwrap();
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[1].widths, [2, 14]);
    assert_eq!(rows[1].experts, 72 * 28);
    assert_eq!(rows[1].decode_us, 4321);
    let padded = format!("QROX_NANO_RAGGED 14 4 5\n{full}{full}");
    let rows = steps(padded.as_bytes()).unwrap();
    assert_eq!((rows[0].padding, rows[1].padding), (6, 0));
    for invalid in [
        format!("{full}{short}"),
        format!("{full}QROX_NANO_RAGGED 14 4 5\n"),
        format!("QROX_NANO_RAGGED 14 4 3\n{full}"),
        format!("{short}{end}"),
        full.replacen("14 60 140", "13 60 130", 1),
        full.lines().skip(1).collect::<Vec<_>>().join("\n"),
    ] {
        assert!(steps(invalid.as_bytes()).is_err());
    }
}

fn routes(reader: impl BufRead) -> io::Result<BTreeMap<usize, [u64; 8]>> {
    let mut rows = BTreeMap::new();
    let bad = || io::Error::new(io::ErrorKind::InvalidData, "invalid Nano route histogram");
    for line in reader.lines() {
        let line = line?;
        let mut fields = line.split_ascii_whitespace();
        if fields.next() != Some("QROX_NANO_ROUTES") {
            continue;
        }
        let width: usize = fields.next().ok_or_else(bad)?.parse().map_err(|_| bad())?;
        if !(1..=8).contains(&width) {
            return Err(bad());
        }
        let bins = rows.entry(width).or_insert([0u64; 8]);
        let mut total = 0;
        for (i, bin) in bins.iter_mut().enumerate() {
            let count: u32 = fields.next().ok_or_else(bad)?.parse().map_err(|_| bad())?;
            if i >= width && count > 0 {
                return Err(bad());
            }
            *bin += u64::from(count);
            total += u64::from(count) * (i + 1) as u64;
        }
        if total == 0 || total % width as u64 != 0 || fields.next().is_some() {
            return Err(bad());
        }
    }
    Ok(rows)
}

fn passes(bins: [u64; 8]) -> [u64; 4] {
    let mut result = [0; 4];
    for (i, count) in bins.into_iter().enumerate() {
        result[0] += (i + 1) as u64 * count;
        result[1] += count;
        result[2] += (i + 1).div_ceil(4) as u64 * count;
        result[3] += if i == 7 {
            count
        } else {
            (i + 1).div_ceil(4) as u64 * count
        };
    }
    result
}

#[test]
fn route_passes() {
    let bins = routes(
        &b"noise\nQROX_NANO_ROUTES 8 3 0 0 0 1 0 0 1\nQROX_NANO_ROUTES 8 0 0 0 2 0 0 0 0"[..],
    )
    .unwrap();
    assert_eq!(passes(bins[&8]), [24, 7, 9, 8]);
    for row in [
        "0 1 0 0 0 0 0 0 0",
        "2 0 0 2 0 0 0 0 0",
        "2 1 0 0 0 0 0 0 0",
        "1 1",
    ] {
        assert!(routes(format!("QROX_NANO_ROUTES {row}").as_bytes()).is_err());
    }
}

fn tile_coverage(reader: impl BufRead, size: u64) -> io::Result<BTreeMap<u64, (u128, u128)>> {
    let mut counts = BTreeMap::new();
    let label = format!("QROX_NANO_TILE{size}_ELIGIBLE");
    let invalid = || io::Error::new(io::ErrorKind::InvalidData, "invalid tile coverage");
    for line in reader.lines() {
        let line = line?;
        let mut fields = line.split_whitespace();
        if fields.next() != Some(label.as_str()) {
            continue;
        }
        let mut next = || {
            fields
                .next()
                .and_then(|v| v.parse::<u64>().ok())
                .ok_or_else(invalid)
        };
        let width = next()?;
        let eligible = next()?;
        let total = next()?;
        if width < size
            || eligible % size != 0
            || eligible > total
            || total == 0
            || fields.next().is_some()
        {
            return Err(invalid());
        }
        let entry = counts.entry(width).or_insert((0, 0));
        entry.0 += u128::from(eligible);
        entry.1 += u128::from(total);
    }
    Ok(counts)
}

#[test]
fn tile16_coverage() {
    let trace = b"QROX_NANO_TILE8_ELIGIBLE 24 24 240\nQROX_NANO_TILE16_ELIGIBLE 24 16 240\n";
    assert_eq!(tile_coverage(&trace[..], 16).unwrap()[&24], (16, 240));
    assert!(tile_coverage(&b"QROX_NANO_TILE16_ELIGIBLE 24 8 240"[..], 16).is_err());
}

#[test]
fn tile8_coverage() {
    let trace = b"QROX_NANO_QUEUE 4096 8 40\nQROX_NANO_TILE8_ELIGIBLE 8 0 80\nQROX_NANO_TILE8_ELIGIBLE 8 16 80\nQROX_NANO_TILE8_ELIGIBLE 76 720 760\n";
    let rows = tile_coverage(&trace[..], 8).unwrap();
    assert_eq!(rows[&8], (16, 160));
    assert_eq!(rows[&76], (720, 760));
    for bad in ["8 9 80", "8 88 80", "8 0 0", "7 0 70", "8 8"] {
        assert!(tile_coverage(format!("QROX_NANO_TILE8_ELIGIBLE {bad}").as_bytes(), 8).is_err());
    }
}

fn zeros(reader: impl BufRead) -> io::Result<BTreeMap<u64, [u128; 4]>> {
    let mut counts = BTreeMap::new();
    let invalid = || io::Error::new(io::ErrorKind::InvalidData, "invalid zero counts");
    for line in reader.lines() {
        let line = line?;
        let mut fields = line.split_whitespace();
        if fields.next() != Some("QROX_NANO_ZEROS") {
            continue;
        }
        let mut next = || {
            fields
                .next()
                .and_then(|v| v.parse::<u64>().ok())
                .ok_or_else(invalid)
        };
        let width = next()?;
        let values = [next()?, next()?, next()?, next()?].map(u128::from);
        let [rows, scalar, halves, blocks] = values;
        if width == 0
            || rows == 0
            || scalar > rows * 4096
            || halves * 16 > scalar
            || blocks * 2 > halves
            || fields.next().is_some()
        {
            return Err(invalid());
        }
        let entry = counts.entry(width).or_insert([0; 4]);
        for (sum, v) in entry.iter_mut().zip(values) {
            *sum += v;
        }
    }
    Ok(counts)
}

#[test]
fn zero_coverage() {
    let log =
        b"QROX_NANO_ZEROS 1 1 4096 256 128\nQROX_NANO_QUEUE 768 1 10\nQROX_NANO_ZEROS 1 2 3 0 0\n";
    assert_eq!(zeros(&log[..]).unwrap()[&1], [3, 4099, 256, 128]);
    for bad in [
        "0 1 2 0 0",
        "1 1 4097 0 0",
        "1 1 1 1 0",
        "1 1 128 1 1",
        "1 1 5",
    ] {
        assert!(zeros(format!("QROX_NANO_ZEROS {bad}").as_bytes()).is_err());
    }
}

// Optimistic bound: costs outside the chosen operations stay constant.
// No assumption about an equal amount of work in different graph widths.
fn required_speed(total: f64, component: f64, target: f64) -> f64 {
    if target >= total {
        1.
    } else if total - component >= target {
        f64::INFINITY
    } else {
        component / (target - (total - component))
    }
}

#[test]
fn budget_requires_joint_speedup() {
    assert_eq!(required_speed(100., 80., 40.), 4.);
    assert_eq!(required_speed(100., 80., 20.), f64::INFINITY);
    assert_eq!(required_speed(100., 0., 100.), 1.);
}

fn budget(reader: impl BufRead, prompt: u64, target_ms: f64) -> io::Result<()> {
    let graphs = parse_phase(reader, Some(prompt))?;
    let mut total = 0.;
    let mut expert = 0.;
    let mut q8 = 0.;
    for g in graphs.values().flatten() {
        total += g.us as f64;
        expert += (g.up + g.down) as f64;
        q8 += (g.dense + g.head) as f64;
    }
    let target = target_ms * 1000.;
    if !target.is_finite() || target <= 0. || total == 0. {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "expected decode graphs and a positive finite target",
        ));
    }
    println!("ops_ms={:.2} target_ms={target_ms:.2}", total / 1000.);
    println!("component ms fixed_ms required_speedup");
    for (name, cost) in [("expert", expert), ("q8", q8), ("both", expert + q8)] {
        println!(
            "{name} {:.2} {:.2} {:.3}",
            cost / 1000.,
            (total - cost) / 1000.,
            required_speed(total, cost, target)
        );
    }
    Ok(())
}

// Keep graphs without logits in the denominator. Dense graph widths may
// include prompt positions whose logits were never requested.
fn head_times(groups: &BTreeMap<String, Vec<Graph>>) -> (u64, BTreeMap<i64, (usize, u64)>) {
    let mut times = BTreeMap::new();
    let mut total = 0;
    for g in groups.values().flatten() {
        total += g.us;
        if g.head_width.is_some() || g.head > 0 {
            let row = times.entry(g.head_width.unwrap_or(0)).or_insert((0, 0));
            row.0 += 1;
            row.1 += g.head;
        }
    }
    (total, times)
}

fn head_band(times: &BTreeMap<i64, (usize, u64)>, total: u64, lo: i64, hi: i64) -> (u64, String) {
    let wide: u64 = times.range(lo..=hi).map(|(_, (_, us))| us).sum();
    let ceiling = if !times.is_empty() && times.keys().all(|&w| w > 0) && wide < total {
        format!("{:.4}", total as f64 / (total - wide) as f64)
    } else {
        "unknown".into()
    };
    (wide, ceiling)
}

#[test]
fn head_bands_do_not_overlap() {
    let mut times = BTreeMap::from([(64, (1, 20)), (65, (1, 30)), (256, (1, 20)), (257, (1, 5))]);
    assert_eq!(head_band(&times, 100, 17, 64), (20, "1.2500".into()));
    assert_eq!(head_band(&times, 100, 65, 256), (50, "2.0000".into()));
    times.insert(-1, (1, 10));
    assert_eq!(head_band(&times, 100, 65, 256).1, "unknown");
}

#[test]
fn head_columns_are_independent_of_graph_width() {
    let trace = "QROX_GRAPH_BEGIN\nQROX_NANO_HEAD_WIDTH 19\nQROX_OP Q8_OTHER_B7_PLUS 1 70\nQROX_OP Q8_OUTPUT_B7_PLUS 1 10\nQROX_GRAPH_END\nQROX_GRAPH_BEGIN\nQROX_OP Q8_OTHER_B1 1 15\nQROX_OP Q8_OUTPUT_B1 1 5\nQROX_GRAPH_END\n";
    let groups = parse(trace.as_bytes()).unwrap();
    let (total, times) = head_times(&groups);
    assert_eq!(total, 100);
    assert_eq!(times[&19], (1, 10));
    assert_eq!(times[&0], (1, 5));
    assert!(parse(trace.replace("WIDTH 19", "WIDTH 0").as_bytes()).is_err());
}

// Use the summed duration across all widths so that a short eight-way
// burst cannot hide the cost of finishing at lower occupancy.
fn hotspots(groups: &BTreeMap<String, Vec<Graph>>, mut out: impl io::Write) -> io::Result<()> {
    let mut by_op = BTreeMap::new();
    let mut total = 0u128;
    for g in groups.values().flatten() {
        total += g.us as u128;
        for (name, calls, time) in &g.ops {
            let entry = by_op.entry((name, &g.width)).or_insert((0u128, 0u128));
            entry.0 += *calls as u128;
            entry.1 += *time as u128;
        }
    }
    let mut rows: Vec<_> = by_op.into_iter().collect();
    rows.sort_by_key(|(_, (_, us))| std::cmp::Reverse(*us));
    writeln!(
        out,
        "op width calls ms decode_pct cumulative_pct cumulative_2x_gain cumulative_ceiling"
    )?;
    let mut cumulative = 0;
    for ((name, width), (calls, time)) in rows {
        cumulative += time;
        let share = cumulative as f64 / total as f64;
        let gain = 1. / (1. - share / 2.);
        let ceiling = total as f64 / (total - cumulative) as f64;
        writeln!(
            out,
            "{name} {width} {calls} {:.3} {:.3} {:.3} {gain:.3} {ceiling:.3}",
            time as f64 / 1000.,
            100. * time as f64 / total as f64,
            100. * share
        )?;
    }
    Ok(())
}

#[test]
fn hotspots_weight_widths_and_exclude_prefill() {
    let graph = |n, us| {
        format!("{}QROX_GRAPH_BEGIN\nQROX_OP EXPERT_GATE_UP_mxfp4 28 {us}\nQROX_OP CPY 1 10\nQROX_GRAPH_END\n",
        format!("QROX_NANO_QUEUE 4096 {n} 80\n").repeat(28))
    };
    let trace = graph(20, 5000) + &graph(8, 30) + &graph(8, 20) + &graph(1, 20);
    let groups = parse_graphs(trace.as_bytes(), Some(20), false, true).unwrap();
    let mut result = Vec::new();
    hotspots(&groups, &mut result).unwrap();
    let text = String::from_utf8(result).unwrap();
    assert_eq!(
        text.lines().nth(1),
        Some("EXPERT_GATE_UP_mxfp4 8 56 0.050 50.000 50.000 1.333 2.000")
    );
    assert_eq!(text.lines().count(), 5);
    assert!(text.ends_with("100.000 2.000 inf\n"));
}

// Independent of queue tracing so the same report works with stock experts.
fn phases(reader: impl BufRead) -> io::Result<BTreeMap<(&'static str, u64), [u64; 3]>> {
    let invalid = || {
        io::Error::new(
            io::ErrorKind::InvalidData,
            "missing or invalid Nano phase counters",
        )
    };
    let mut sums = BTreeMap::new();
    for line in reader.lines() {
        let line = line?;
        let (kind, rest, keys) = if let Some((_, rest)) = line.split_once("QROX_NANO_STEP ") {
            ("step", rest, ["tokens=", "decode_us=", "post_us="])
        } else if let Some((_, rest)) = line.split_once("QROX_NANO_DRAFT ") {
            ("draft", rest, ["slots=", "proposals=", "us="])
        } else {
            continue;
        };
        let mut fields = rest.split_ascii_whitespace();
        let mut values = [0u64; 3];
        for (value, key) in values.iter_mut().zip(keys) {
            *value = fields
                .next()
                .and_then(|f| f.strip_prefix(key))
                .and_then(|v| v.parse().ok())
                .ok_or_else(invalid)?;
        }
        let [width, a, b] = values;
        if width == 0 && kind == "step" {
            return Err(invalid());
        }
        let row = sums.entry((kind, width)).or_insert([0u64; 3]);
        for (sum, value) in row.iter_mut().zip([1, a, b]) {
            *sum = sum.checked_add(value).ok_or_else(invalid)?;
        }
    }
    if !sums.keys().any(|k| k.0 == "step") {
        return Err(invalid());
    }
    Ok(sums)
}

#[test]
fn phases_separate_draft_slots_from_decode_columns() {
    let rows=phases(&b"log QROX_NANO_STEP tokens=8 decode_us=100 post_us=4\nQROX_NANO_DRAFT slots=8 proposals=5 us=2\nQROX_NANO_STEP tokens=8 decode_us=50 post_us=7\nQROX_NANO_STEP tokens=13 decode_us=120 post_us=10"[..]).unwrap();
    assert_eq!(rows[&("step", 8)], [2, 150, 11]);
    assert_eq!(rows[&("draft", 8)], [1, 5, 2]);
    assert_eq!(rows[&("step", 13)], [1, 120, 10]);
    assert!(phases(&b"QROX_NANO_STEP tokens=1 decode_us=8"[..]).is_err());
    assert!(phases(&b"unrelated"[..]).is_err());
}

fn main() -> io::Result<()> {
    if std::env::args().nth(1).as_deref() == Some("--phases") {
        for ((kind, width), [count, a, b]) in phases(io::stdin().lock())? {
            if kind == "step" {
                println!("step tokens={width} count={count} decode_us={a} post_us={b}");
            } else {
                println!("draft slots={width} count={count} proposals={a} draft_us={b}");
            }
        }
        return Ok(());
    }
    if std::env::args().nth(1).as_deref() == Some("--budget") {
        let invalid = || {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "expected --budget PROMPT_COLUMNS TARGET_DECODE_MS",
            )
        };
        let mut args = std::env::args().skip(2);
        let prompt = args
            .next()
            .and_then(|v| v.parse().ok())
            .ok_or_else(invalid)?;
        let target = args
            .next()
            .and_then(|v| v.parse().ok())
            .ok_or_else(invalid)?;
        return budget(io::stdin().lock(), prompt, target);
    }
    if std::env::args().nth(1).as_deref() == Some("--batch-pages") {
        return pages::report_batches(io::stdin().lock());
    }
    if std::env::args().nth(1).as_deref() == Some("--pages") {
        return pages::report(io::stdin().lock());
    }
    if std::env::args().nth(1).as_deref() == Some("--zeros") {
        println!("width rows zero_pct zero16_pct zero32_pct");
        for (width, [rows, scalar, halves, blocks]) in zeros(io::stdin().lock())? {
            let pct = |v: u128| 100.0 * v as f64 / (4096 * rows) as f64;
            println!(
                "{width} {rows} {:.3} {:.3} {:.3}",
                pct(scalar),
                pct(16 * halves),
                pct(32 * blocks)
            );
        }
        return Ok(());
    }
    if std::env::args().nth(1).as_deref() == Some("--verification-budget") {
        let mut args = std::env::args().skip(2);
        let mut count = || {
            args.next()
                .and_then(|v| v.parse::<u128>().ok())
                .ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "expected --verification-budget SKIP_TRACED_COLUMNS USEFUL_DECODE_COLUMNS",
                    )
                })
        };
        let prompt = count()?;
        let useful = count()?;
        let d = verification_budget(io::stdin().lock(), prompt, useful)?;
        let gb = (d.expert_bytes() + d.q8_bytes()) as f64 / 1e9;
        println!("graphs evaluated useful layer_experts logical_GB logical_GB_per_useful");
        println!(
            "{} {} {useful} {} {gb:.3} {:.4}",
            d.graphs,
            d.columns,
            d.experts,
            gb / useful as f64
        );
        return Ok(());
    }
    if std::env::args().nth(1).as_deref() == Some("--route-budget") {
        let invalid = || {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "expected --route-budget WIDTH TARGET_TPS",
            )
        };
        let width = std::env::args()
            .nth(2)
            .and_then(|x| x.parse().ok())
            .ok_or_else(invalid)?;
        let target: f64 = std::env::args()
            .nth(3)
            .and_then(|x| x.parse().ok())
            .filter(|x: &f64| x.is_finite() && *x > 0.)
            .ok_or_else(invalid)?;
        let (d, packed) = route_budget(io::stdin().lock(), width)?;
        let gb = (d.expert_bytes() + d.q8_bytes()) as f64 / d.columns as f64 / 1e9;
        println!("width graphs columns layer_experts four_col_routes total_routes logical_GB_per_token target_tps logical_GB_per_s");
        println!(
            "{width} {} {} {} {packed} {} {gb:.4} {target:.2} {:.2}",
            d.graphs,
            d.columns,
            d.experts,
            d.columns * 280,
            gb * target
        );
        return Ok(());
    }
    if std::env::args().nth(1).as_deref() == Some("--routes") {
        println!("width routes unique passes4 passes_tile8 n1 n2 n3 n4 n5 n6 n7 n8");
        for (width, bins) in routes(io::stdin().lock())? {
            let [total, unique, four, eight] = passes(bins);
            print!("{width} {total} {unique} {four} {eight}");
            for count in bins {
                print!(" {count}");
            }
            println!();
        }
        return Ok(());
    }
    if let Some(arg @ ("--tile8" | "--tile16")) = std::env::args().nth(1).as_deref() {
        println!("width eligible_routes total_routes eligible_pct");
        for (width, (eligible, total)) in
            tile_coverage(io::stdin().lock(), if arg == "--tile16" { 16 } else { 8 })?
        {
            println!(
                "{width} {eligible} {total} {:.2}",
                100.0 * eligible as f64 / total as f64
            );
        }
        return Ok(());
    }
    if std::env::args().nth(1).as_deref() == Some("--wait") {
        let rows = waits(io::stdin().lock())?;
        println!("routed_ops width worker_samples up_wait_pct down_wait_pct other_wait_pct total_wait_pct hint_pct up_chunk_pct down_chunk_pct");
        for ((ops, width), w) in rows {
            let pct = |x: u128| 100.0 * x as f64 / w.elapsed as f64;
            let phases = match w.phases {
                Some([h, u, d]) => format!("{:.1} {:.1} {:.1}", pct(h), pct(u), pct(d)),
                None => "unknown unknown unknown".to_owned(),
            };
            println!(
                "{ops} {width} {} {:.1} {:.1} {:.1} {:.1} {phases}",
                w.samples,
                pct(w.up),
                pct(w.down),
                pct(w.other),
                pct(w.up + w.down + w.other)
            );
        }
        return Ok(());
    }
    if std::env::args().nth(1).as_deref() == Some("--decode-weights") {
        let prompt = std::env::args()
            .nth(2)
            .and_then(|s| s.parse().ok())
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "expected --decode-weights PROMPT_COLUMNS",
                )
            })?;
        let d = decode_weights(&steps(io::stdin().lock())?, prompt)?;
        let gib = |bytes: u128| bytes as f64 / (1u64 << 30) as f64;
        println!(
            "steps graphs columns layer_experts decode_us est_q8_GiB est_mxfp4_GiB est_total_GiB"
        );
        println!(
            "{} {} {} {} {} {:.3} {:.3} {:.3}",
            d.steps,
            d.graphs,
            d.columns,
            d.experts,
            d.decode_us,
            gib(d.q8_bytes()),
            gib(d.expert_bytes()),
            gib(d.q8_bytes() + d.expert_bytes())
        );
        return Ok(());
    }
    if std::env::args().nth(1).as_deref() == Some("--padding") {
        let rows = steps(io::stdin().lock())?;
        println!("step graphs columns extra_recurrent_columns decode_us");
        for (i, step) in rows.iter().enumerate() {
            println!(
                "{} {} {} {} {}",
                i + 1,
                step.widths.len(),
                step.widths.iter().sum::<u64>(),
                step.padding,
                step.decode_us
            );
        }
        return Ok(());
    }
    if std::env::args().nth(1).as_deref() == Some("--steps") {
        let rows = steps(io::stdin().lock())?;
        println!("step graphs columns layer_experts decode_us widths");
        for (i, step) in rows.iter().enumerate() {
            let columns = step.widths.iter().sum::<u64>();
            let widths = step
                .widths
                .iter()
                .map(u64::to_string)
                .collect::<Vec<_>>()
                .join(",");
            println!(
                "{} {} {columns} {} {} {widths}",
                i + 1,
                step.widths.len(),
                step.experts,
                step.decode_us
            );
        }
        return Ok(());
    }
    if std::env::args().nth(1).as_deref() == Some("--reuse") {
        let prompt = std::env::args()
            .nth(2)
            .and_then(|s| s.parse().ok())
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "expected --reuse PROMPT_COLUMNS",
                )
            })?;
        let groups = parse_with_reuse(io::stdin().lock(), Some(prompt), true)?;
        println!("up_calls width graphs routes unique shared_pct up_us_per_unique");
        for (key, graphs) in groups {
            let n = graphs.len();
            let total = graphs[0].width.parse::<u128>().unwrap() * 280 * n as u128;
            let distinct = graphs.iter().map(|g| g.unique).sum::<u64>();
            let up = graphs.iter().map(|g| g.up as f64).sum::<f64>();
            println!(
                "{key} {n} {total} {distinct} {:.2} {:.2}",
                100.0 * (1.0 - distinct as f64 / total as f64),
                up / distinct as f64
            );
        }
        return Ok(());
    }
    let heads = std::env::args().nth(1).as_deref() == Some("--heads");
    let hot = std::env::args().nth(1).as_deref() == Some("--hotspots");
    let groups = if hot || heads || std::env::args().nth(1).as_deref() == Some("--decode") {
        let prompt = std::env::args()
            .nth(2)
            .and_then(|v| v.parse().ok())
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "expected --decode, --hotspots or --heads followed by PROMPT_COLUMNS",
                )
            })?;
        parse_graphs(io::stdin().lock(), Some(prompt), false, hot)?
    } else {
        parse(io::stdin().lock())?
    };
    if hot {
        return hotspots(&groups, io::stdout().lock());
    }
    if heads {
        let (total, times) = head_times(&groups);
        println!("head_columns graphs head_ms all_ops_pct");
        for (&width, &(graphs, us)) in &times {
            let label = match width {
                -1 => "mixed".into(),
                0 => "unknown".into(),
                _ => width.to_string(),
            };
            println!(
                "{label} {graphs} {:.3} {:.3}",
                us as f64 / 1000.,
                100. * us as f64 / total as f64
            );
        }
        for (lo, hi) in [(17, 64), (65, 256)] {
            let (wide, ceiling) = head_band(&times, total, lo, hi);
            println!(
                "head_{lo}_{hi}_us={wide} all_ops_us={total} head_{lo}_{hi}_ceiling={ceiling}"
            );
        }
        return Ok(());
    }
    println!("up_calls width graphs mean_ms up_pct down_pct dense_pct head_pct read_MiB_per_graph expert_only_ceiling cpu_cores");
    for (width, rows) in groups {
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
    let trace="QROX_GRAPH_BEGIN\nQROX_OP Q8_OUTPUT_B1 1 7\nQROX_OP Q8_OTHER_B7_PLUS@3072x24 32 5\nQROX_OP Q8_OTHER_B7_PLUS@3072x9216 352 16\nQROX_IO pageins bytes 3 4096\nQROX_GRAPH_END\n";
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

#[test]
fn decode_skips_only_whole_prefill_graphs() {
    let graph = |n, layers| {
        format!(
            "{}QROX_GRAPH_BEGIN\nQROX_OP EXPERT_GATE_UP_mxfp4 28 123\nQROX_GRAPH_END\n",
            format!("QROX_NANO_QUEUE 4096 {n} 80\n").repeat(layers)
        )
    };
    let trace = graph(12, 28) + &graph(4, 28) + &graph(8, 28);
    let groups = parse_phase(trace.as_bytes(), Some(16)).unwrap();
    assert_eq!(groups.len(), 1);
    assert_eq!(groups["28 8"].len(), 1);
    for bad in [15, 24, 25] {
        assert!(parse_phase(trace.as_bytes(), Some(bad)).is_err());
    }
    assert!(parse_phase(graph(8, 27).as_bytes(), Some(0)).is_err());
    assert!(parse_phase((trace + "QROX_NANO_QUEUE 4096 8 1\n").as_bytes(), Some(0)).is_err());
}

#[test]
fn reuse_pairs_each_layer_and_excludes_prefill() {
    let graph = |n, record| {
        format!(
            "{}QROX_GRAPH_BEGIN\nQROX_OP EXPERT_GATE_UP_mxfp4 28 123\nQROX_GRAPH_END\n",
            format!("{record}\nQROX_NANO_QUEUE 4096 {n} 80\n").repeat(28)
        )
    };
    let wide = graph(14, "QROX_NANO_UNIQUE 14 60 140");
    let small = graph(2, "QROX_NANO_ROUTES 2 4 8 0 0 0 0 0 0");
    let trace = wide.clone() + &small + &wide;
    let groups = parse_with_reuse(trace.as_bytes(), Some(14), true).unwrap();
    assert_eq!(groups["28 14"].len(), 1);
    assert_eq!(groups["28 14"][0].unique, 28 * 60);
    assert_eq!(groups["28 2"][0].unique, 28 * 12);
    for bad in [
        "",
        "QROX_NANO_UNIQUE 14 1 140",
        "QROX_NANO_UNIQUE 13 60 130",
        "QROX_NANO_UNIQUE 14 60 141",
        "QROX_NANO_UNIQUE 14 60 140 extra",
    ] {
        assert!(parse_with_reuse(graph(14, bad).as_bytes(), Some(0), true).is_err());
    }
}
