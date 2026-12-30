//! Replay greedy COPY on two lines of decimal token IDs (prompt, completion).
//! Pass --checkpoint to model a full state restore on a rejected draft.
//! With --group, concatenate prompt/completion pairs, one per concurrent slot.
//! --ragged N also estimates merged graphs and extra recurrent positions.
//! --refill N starts the next waiting pair on the step after a slot finishes.
//! --order MODE reads one prompt per line and emits zero-based dispatch indices.
//! Never expose future output to the drafter. No model or server needed.
use qrox::nano_copy::continuation;

#[derive(Default, Debug)]
struct Stats {
    calls: usize,
    retries: usize,
    replayed: usize,
    proposed: usize,
    accepted: usize,
    width: [usize; 32],
}

#[derive(Clone, Copy)]
enum Mode<'a> {
    Baseline(&'a [i32; 1110]),
    Sequence(&'a [i32; 1110]),
    Suffix(usize),
    Consensus,
    Anchor,
    Unaligned,
    Hybrid,
}

#[cfg(test)]
fn replay(tokens: &[i32], prompt: usize, mode: Mode, depth: usize) -> Stats {
    simulate(tokens, prompt, mode, depth, false)
}

#[cfg(test)]
fn simulate(tokens: &[i32], prompt: usize, mode: Mode, depth: usize, checkpoint: bool) -> Stats {
    simulate_policy(tokens, prompt, mode, depth, checkpoint, None)
}

fn simulate_policy(
    tokens: &[i32],
    prompt: usize,
    mode: Mode,
    depth: usize,
    checkpoint: bool,
    cost: Option<u32>,
) -> Stats {
    let mut window = qrox::nano_copy::cost::CostWindow::default();
    let mut stats = Stats::default();
    // The first generated token comes from prefill. Reserve one target
    // sample at the end of each graph, including the final decode step.
    let mut pos = prompt;
    while pos + 1 < tokens.len() {
        let history = &tokens[..pos];
        let mut buf = [0; 31];
        let draft = match mode {
            Mode::Sequence(ids) | Mode::Baseline(ids) => {
                let len = qrox::nano_copy::sequence_with_recovery(
                    history,
                    tokens[pos],
                    prompt,
                    ids,
                    &mut buf[..depth],
                    matches!(mode, Mode::Sequence(_)),
                );
                &buf[..len]
            }
            Mode::Anchor => qrox::nano_copy::anchored(history, tokens[pos], depth),
            Mode::Unaligned => {
                qrox::nano_copy::unaligned_hybrid(history, tokens[pos], depth, prompt)
            }
            Mode::Hybrid => qrox::nano_copy::hybrid(history, tokens[pos], depth, prompt),
            Mode::Consensus => qrox::nano_copy::consensus(history, tokens[pos], depth),
            Mode::Suffix(min) => &history[continuation(history, tokens[pos], min)..],
        };
        let n = depth.min(draft.len()).min(tokens.len() - pos - 2);
        let n = cost.map_or(n, |p| window.choose(n, p));
        let accepted = draft[..n]
            .iter()
            .zip(&tokens[pos + 1..])
            .take_while(|(a, b)| a == b)
            .count();
        if cost.is_some() {
            window.observe(n, accepted);
        }
        stats.calls += 1;
        stats.proposed += n;
        stats.width[n] += 1;
        if checkpoint && accepted < n {
            // The failed graph is discarded. Retry with the matching prefix
            // and the target correction, then sample one more token. The
            // server charges the original proposal only once.
            stats.retries += 1;
            stats.calls += 1;
            stats.replayed += accepted + 1;
            stats.width[accepted + 1] += 1;
            stats.accepted += accepted;
            pos += accepted + 2;
            continue;
        }
        stats.accepted += accepted;
        pos += 1 + accepted;
    }
    stats
}

/// Approximate recurrent graph counts by distinct verification widths per step.
/// All slots start together. Count rejected positions, without checkpoint restores.
fn refill(active: &mut [usize], finished: &[usize], next: &mut impl Iterator<Item = usize>) {
    for i in active {
        if finished[*i] != 0 {
            let Some(id) = next.next() else { break };
            *i = id;
        }
    }
}

#[test]
fn refill_keeps_live_requests_and_drains_in_order() {
    let mut active = [0, 1, 2];
    let mut next = [3, 4, 5].into_iter();
    refill(&mut active, &[1, 0, 1, 0, 0, 0], &mut next);
    assert_eq!(active, [3, 1, 4]);
    refill(&mut active, &[1, 2, 1, 0, 2, 0], &mut next);
    assert_eq!(active, [3, 5, 4]);
    assert_eq!(next.len(), 0);
    refill(&mut active, &[1, 2, 1, 3, 2, 3], &mut next);
    assert_eq!(next.len(), 0);
}

fn record_widths(rows: &[u32], merged: bool, counts: &mut [usize; 257]) {
    if merged {
        counts[rows.iter().sum::<u32>() as usize] += 1;
        return;
    }
    let mut groups = [0usize; 33];
    for &width in rows {
        groups[width as usize] += width as usize;
    }
    for n in groups.into_iter().filter(|&n| n > 0) {
        counts[n] += 1;
    }
}

// Price the actual width histogram, not the number of eight-column panels.
// Use a single run's packed timings. A second run must be selected explicitly
// by filtering the log so unrelated hosts or configurations cannot be mixed.
struct HeadCosts(Vec<(usize, f64)>);

impl HeadCosts {
    fn parse(log: &str) -> Result<Self, &'static str> {
        let mut samples = Vec::new();
        for line in log.lines() {
            let Some((_, fields)) = line.split_once("graph panel16 k=3072 n=262144 cols=") else {
                continue;
            };
            let mut fields = fields.split_whitespace();
            let n = fields
                .next()
                .and_then(|v| v.parse::<usize>().ok())
                .ok_or("missing width")?;
            let ms = fields
                .find_map(|v| v.strip_prefix("packed_ms="))
                .and_then(|v| v.parse::<f64>().ok())
                .ok_or("missing packed timing")?;
            if n == 0 || !ms.is_finite() || ms <= 0.0 {
                return Err("invalid head timing");
            }
            samples.push((n, ms));
        }
        samples.sort_by_key(|s| s.0);
        if samples.len() < 2 || samples[0].0 != 1 || samples.windows(2).any(|p| p[0].0 == p[1].0) {
            return Err("supply one packed head run with distinct widths starting at one");
        }
        Ok(Self(samples))
    }

    fn estimate(&self, counts: &[usize; 257]) -> (f64, usize, usize) {
        let (mut total, mut interpolated, mut extrapolated) = (0., 0, 0);
        for (n, &count) in counts.iter().enumerate().skip(1).filter(|(_, v)| **v != 0) {
            let idx = self.0.partition_point(|&(w, _)| w < n);
            let cost = match self.0.get(idx) {
                Some(&(w, t)) if n == w => t,
                Some(&(w, t)) => {
                    interpolated += n * count;
                    let (lo, base) = self.0[idx - 1];
                    base + (t - base) * (n - lo) as f64 / (w - lo) as f64
                }
                None => {
                    extrapolated += n * count;
                    let (w, t) = self.0[idx - 1];
                    t * n as f64 / w as f64
                }
            };
            total += cost * count as f64;
        }
        (total, interpolated, extrapolated)
    }
}

#[test]
fn replay_head_costs_distinguish_unmeasured_positions() {
    let a = "graph panel16 k=3072 n=262144 cols=1 ggml_ms=3 packed_ms=2";
    let b = "graph panel16 k=3072 n=262144 cols=3 packed_ms=6 gain=2";
    let costs = HeadCosts::parse(&format!("{b}\n{a}")).unwrap();
    let mut counts = [0; 257];
    counts[1] = 2;
    counts[2] = 3;
    counts[4] = 1;
    assert_eq!(costs.estimate(&counts), (24., 6, 4));
    assert!(HeadCosts::parse(&format!("{a}\n{b}\n{a}")).is_err());
    assert!(HeadCosts::parse(&format!("{a}\n{}", b.replace("=6", "=NaN"))).is_err());
}

fn panel_passes(counts: &[usize; 257]) -> usize {
    counts
        .iter()
        .enumerate()
        .map(|(n, count)| count * n.div_ceil(8))
        .sum()
}

#[test]
fn large_dot16_panel_reads_follow_graph_splits() {
    let rows = [1, 1, 1, 1, 1, 1, 1, 9];
    let mut counts = [0; 257];
    record_widths(&rows, true, &mut counts);
    assert_eq!(counts[16], 1);
    assert_eq!(panel_passes(&counts), 2);
    counts.fill(0);
    record_widths(&rows, false, &mut counts);
    assert_eq!((counts[7], counts[9]), (1, 1));
    assert_eq!(panel_passes(&counts), 3);
    record_widths(&[8, 8], false, &mut counts);
    assert_eq!(counts[16], 1);
    assert_eq!(panel_passes(&counts), 5);
    record_widths(&[32; 8], true, &mut counts);
    assert_eq!(counts[256], 1);
}

fn merged_width(lengths: &[u32], ratio: usize) -> usize {
    let mut expand = [0; 256];
    let mut compact = [0; 256];
    // At most 8 sequences of width <= 32. Use the server's padding limit.
    unsafe {
        qrox::nano_copy::qrox_nano_rows_with_ratio(
            lengths.as_ptr(),
            lengths.len(),
            32,
            256,
            expand.as_mut_ptr(),
            compact.as_mut_ptr(),
            ratio,
        )
    }
}

#[test]
fn ragged_width_tracks_server_fallback() {
    assert_eq!(merged_width(&[1, 1, 1, 1, 8, 8, 8, 8], 4), 8);
    assert_eq!(merged_width(&[1, 1, 1, 1, 1, 1, 1, 8], 4), 0);
    assert_eq!(merged_width(&[1, 1, 1, 1, 1, 1, 1, 8], 8), 8);
    assert_eq!(merged_width(&[8, 8], 4), 0);
}

fn extend_quotes(
    drafts: &mut [(usize, usize, [i32; 30])],
    slots: &[(Vec<i32>, usize)],
    pos: &[usize],
) {
    if (1..=8).contains(&drafts.len())
        && drafts.iter_mut().all(|(i, n, buf)| {
            let (tokens, prompt) = &slots[*i];
            let p = pos[*i];
            *n == 16
                && tokens.len() - p - 2 >= 23
                && qrox::nano_copy::quote_panel(&tokens[..p], tokens[p], *prompt, &mut buf[..23])
        })
    {
        for (_, n, _) in drafts {
            *n = 23;
        }
    }
}

#[test]
fn quote_batch_requires_every_active_slot() {
    let mut slots = Vec::new();
    let mut drafts = Vec::new();
    for i in 0..8 {
        let mut tokens: Vec<_> = (10000..10200).collect();
        tokens.extend_from_within(i..i + 150);
        let mut buf = [0; 30];
        buf[..16].copy_from_slice(&tokens[i + 97..i + 113]);
        slots.push((tokens, 200));
        drafts.push((i, 16, buf));
    }
    let pos = [296; 8];
    let mut last = drafts[7..].to_vec();
    extend_quotes(&mut last, &slots, &pos);
    assert_eq!(last[0].1, 23);
    assert_eq!(last[0].2[..23], slots[7].0[104..127]);
    let mut full = drafts.clone();
    extend_quotes(&mut full, &slots, &pos);
    for (i, n, buf) in full {
        assert_eq!(n, 23);
        assert_eq!(buf[..n], slots[i].0[i + 97..i + 120]);
    }
    for truncated in [false, true] {
        let mut partial = slots.clone();
        if truncated {
            partial[7].0.truncate(320);
        } else {
            partial[7].0[200] += 1;
        }
        let mut batch = drafts.clone();
        extend_quotes(&mut batch, &partial, &pos);
        for (i, n, buf) in batch {
            assert_eq!(n, 16);
            assert_eq!(buf[..n], drafts[i].2[..n]);
        }
    }
}

// Order only by prompt IDs. Stable ties retain arrival order even if the
// completions differ. The permutation maps dispatch index to original ID.
fn dispatch_order(prompts: &[&[i32]], mode: &str) -> Result<Vec<usize>, &'static str> {
    let mut order: Vec<_> = (0..prompts.len()).collect();
    match mode {
        "fifo" => (),
        "prefix" => order.sort_by_key(|&i| prompts[i]),
        "suffix" => order.sort_by(|&a, &b| prompts[a].iter().rev().cmp(prompts[b].iter().rev())),
        "length" => order.sort_by_key(|&i| prompts[i].len()),
        _ => return Err("expected fifo, prefix, suffix or length"),
    }
    Ok(order)
}

#[test]
fn schedule_preserves_equal_prompts_and_numeric_order() {
    let prompts: &[&[i32]] = &[&[10, 1], &[2, 3], &[10, 1], &[1]];
    assert_eq!(dispatch_order(prompts, "prefix").unwrap(), [3, 1, 0, 2]);
    assert_eq!(dispatch_order(prompts, "suffix").unwrap(), [3, 0, 2, 1]);
    assert_eq!(dispatch_order(prompts, "length").unwrap(), [3, 0, 1, 2]);
    assert!(dispatch_order(prompts, "unknown").is_err());
}

fn replay_groups(
    ragged: bool,
    limit: usize,
    input: &str,
    ids: &[i32; 1110],
) -> Result<(), Box<dyn std::error::Error>> {
    let costs = if limit <= 8 {
        std::env::var_os("QROX_REPLAY_HEAD_LOG")
            .map(std::fs::read_to_string)
            .transpose()?
            .as_deref()
            .map(HeadCosts::parse)
            .transpose()?
    } else {
        None
    };
    let trace_widths = ragged
        || costs.is_some()
        || (limit <= 8 && std::env::var_os("QROX_REPLAY_WIDTHS").is_some());
    let mut lines = input.lines();
    let mut slots = Vec::new();
    while let Some(prompt) = lines.next() {
        let mut tokens = prompt
            .split_whitespace()
            .map(str::parse::<i32>)
            .collect::<Result<Vec<_>, _>>()?;
        let start = tokens.len();
        for word in lines.next().ok_or("missing completion")?.split_whitespace() {
            tokens.push(word.parse()?);
        }
        if start == 0 || tokens.len() <= start + 1 {
            return Err("invalid slot".into());
        }
        slots.push((tokens, start));
    }
    if slots.is_empty() || limit == 0 {
        return Err("no slots".into());
    }
    let mode = std::env::var("QROX_REPLAY_ORDER").unwrap_or_else(|_| "fifo".into());
    let order = dispatch_order(
        &slots
            .iter()
            .map(|(tokens, start)| &tokens[..*start])
            .collect::<Vec<_>>(),
        &mode,
    )?;
    let trace_misses = std::env::var_os("QROX_REPLAY_MISSES").is_some();
    let quote_batch = std::env::var("QROX_NANO_QUOTE_BATCH").as_deref() == Ok("1");
    for policy in [
        "independent",
        "minimum",
        "group",
        "gain",
        "refill",
        "cap2",
        "cap4",
        "cap8",
        "cap8-panel",
    ] {
        if !ragged && policy.starts_with("cap") {
            continue;
        }

        let (mut padding, mut saved) = (0usize, 0u32);
        let mut counts = [0; 257];
        let mut finished = vec![0; slots.len()];
        let mut pos: Vec<_> = slots.iter().map(|s| s.1).collect();
        let (mut steps, mut graphs, mut positions, mut accepted, mut rejected) = (0, 0, 0, 0, 0);
        let mut next = order.iter().copied();
        let mut active: Vec<_> = next.by_ref().take(limit).collect();
        loop {
            let mut drafts = Vec::new();
            for &i in &active {
                let (tokens, prompt) = &slots[i];
                let p = pos[i];
                if p + 1 >= tokens.len() {
                    continue;
                }
                let mut buf = [0; 30];
                let n = qrox::nano_copy::sequence_for_slots(
                    &tokens[..p],
                    tokens[p],
                    *prompt,
                    ids,
                    &mut buf,
                    true,
                    limit == 1,
                )
                .min(tokens.len() - p - 2);
                drafts.push((i, n, buf));
            }
            if drafts.is_empty() {
                break;
            }
            if quote_batch && ragged && policy == "cap8" && (2..=8).contains(&limit) {
                extend_quotes(&mut drafts, &slots, &pos);
            }
            let lengths: Vec<_> = drafts.iter().map(|d| d.1).collect();
            let minimum = *lengths.iter().min().unwrap();
            let group = if policy == "refill" {
                qrox::nano_copy::refill_depth(&lengths)
            } else if policy == "gain" {
                qrox::nano_copy::gain_depth(&lengths)
            } else {
                qrox::nano_copy::group_depth(&lengths)
            };
            let cap = if policy == "cap8-panel" {
                qrox::nano_copy::panel_depth(&lengths)
            } else if policy == "cap4" {
                qrox::nano_copy::merged_depth(&lengths)
            } else if policy == "cap2" {
                qrox::nano_copy::capped_depth(&lengths)
            } else {
                usize::MAX
            };
            let mut widths = 0u32;
            let mut rows = [0; 8];
            for (slot, (i, n, buf)) in drafts.into_iter().enumerate() {
                let keep = match policy {
                    "independent" | "cap2" | "cap4" | "cap8" | "cap8-panel" => n.min(cap),
                    "group" | "gain" | "refill" if n >= group => group,
                    _ => minimum,
                };
                widths |= 1 << keep;
                if trace_widths {
                    rows[slot] = (keep + 1) as u32;
                }
                let target = &slots[i].0[pos[i] + 1..];
                let hit = buf[..keep]
                    .iter()
                    .zip(target)
                    .take_while(|(a, b)| a == b)
                    .count();
                if trace_misses && policy == "cap8" && hit < keep {
                    eprintln!(
                        "miss slot={i} offset={} proposed={keep} accepted={hit} wasted={}",
                        pos[i] - slots[i].1 + 1,
                        keep - hit
                    );
                }
                pos[i] += hit + 1;
                if pos[i] + 1 == slots[i].0.len() {
                    finished[i] = steps + 1;
                }
                accepted += hit;
                rejected += keep - hit;
                positions += keep + 1;
            }
            if trace_widths {
                let rows = &rows[..lengths.len()];
                let width = if ragged {
                    merged_width(
                        rows,
                        if matches!(policy, "cap8" | "cap8-panel") {
                            8
                        } else {
                            4
                        },
                    )
                } else {
                    0
                };
                record_widths(rows, width != 0, &mut counts);
                if width != 0 {
                    saved += widths.count_ones() - 1;
                    padding += width * rows.len() - rows.iter().sum::<u32>() as usize;
                }
            }
            refill(&mut active, &finished, &mut next);
            graphs += widths.count_ones();
            steps += 1;
        }
        if ragged {
            print!("graphs={} saved={saved} padding={padding} ", graphs - saved);
        }
        print!("{policy} steps={steps} widths={graphs} positions={positions} accepted={accepted} rejected={rejected}");
        if trace_widths {
            let passes = panel_passes(&counts);
            assert_eq!(counts.iter().sum::<usize>(), (graphs - saved) as usize);
            print!(" passes={passes}");
            if let Some(costs) = &costs {
                let (ms, interp, extra) = costs.estimate(&counts);
                print!(" estimated_head_ms={ms:.3} interpolated_positions={interp} extrapolated_positions={extra}");
            }
            if std::env::var_os("QROX_REPLAY_WIDTHS").is_some() {
                print!(" columns=");
                for (n, count) in counts.iter().enumerate().filter(|(_, count)| **count != 0) {
                    print!("{n}:{count},");
                }
            }
        }
        println!(" finished={finished:?}");
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    if let [flag, mode] = std::env::args().skip(1).collect::<Vec<_>>().as_slice() {
        if flag == "--order" {
            let prompts = std::io::stdin()
                .lines()
                .map(|line| -> Result<Vec<i32>, Box<dyn std::error::Error>> {
                    let tokens = line?
                        .split_whitespace()
                        .map(str::parse)
                        .collect::<Result<Vec<_>, _>>()?;
                    if tokens.is_empty() {
                        return Err("empty prompt".into());
                    }
                    Ok(tokens)
                })
                .collect::<Result<Vec<_>, _>>()?;
            for i in dispatch_order(&prompts.iter().map(Vec::as_slice).collect::<Vec<_>>(), mode)? {
                println!("{i}");
            }
            return Ok(());
        }
    }
    let ids = std::env::var_os("QROX_DECIMAL_IDS")
        .map(std::fs::read_to_string)
        .transpose()?
        .map(|s| -> Result<[i32; 1110], Box<dyn std::error::Error>> {
            Ok(s.split_whitespace()
                .map(str::parse)
                .collect::<Result<Vec<_>, _>>()?
                .try_into()
                .map_err(|_| "expected 1110 decimal IDs")?)
        })
        .transpose()?;
    let cost = std::env::var("QROX_REPLAY_COST_PCT")
        .ok()
        .map(|s| s.parse::<u32>())
        .transpose()?;
    if cost.is_some_and(|p| p > 999) {
        return Err("expected QROX_REPLAY_COST_PCT in 0..999".into());
    }
    let checkpoint = match std::env::args().skip(1).collect::<Vec<_>>().as_slice() {
        [] => false,
        args if matches!(args, [flag] if flag == "--group")
            || matches!(args, [flag, _] if flag == "--refill" || flag == "--ragged") =>
        {
            let limit = match args {
                [_, n] => n
                    .parse::<usize>()
                    .ok()
                    .filter(|n| (1..=8).contains(n))
                    .ok_or("expected 1..8 slots")?,
                _ => usize::MAX,
            };
            if cost.is_some() {
                return Err("cost policy requires single-slot replay".into());
            }
            return replay_groups(
                args[0] == "--ragged",
                limit,
                &std::io::read_to_string(std::io::stdin())?,
                ids.as_ref().unwrap_or(&[-1; 1110]),
            );
        }
        [flag] if flag == "--checkpoint" => true,
        _ => {
            return Err(
                "usage: nano_replay [--order fifo|prefix|suffix|length | --checkpoint | --group | --refill N | --ragged N]".into(),
            )
        }
    };
    let input = std::io::read_to_string(std::io::stdin())?;
    let mut lines = input.lines();
    let mut tokens = Vec::new();
    let mut prompt = 0;
    for i in 0..2 {
        let line = lines
            .next()
            .ok_or("expected prompt and completion token IDs")?;
        for word in line.split_whitespace() {
            tokens.push(word.parse::<i32>()?);
        }
        if i == 0 {
            prompt = tokens.len();
        }
    }
    if lines.next().is_some() || prompt == 0 || tokens.len() <= prompt + 1 {
        return Err(
            "expected two lines, a nonempty prompt and at least two generated tokens".into(),
        );
    }
    let steps = tokens.len() - prompt - 1;
    for mode in [
        Mode::Suffix(3),
        Mode::Suffix(2),
        Mode::Suffix(1),
        Mode::Consensus,
        Mode::Anchor,
        Mode::Unaligned,
        Mode::Hybrid,
    ]
    .into_iter()
    .chain(ids.as_ref().map(Mode::Baseline))
    .chain(ids.as_ref().map(Mode::Sequence))
    {
        let label = match mode {
            Mode::Suffix(min) => format!("min={min}"),
            Mode::Anchor => "anchored".into(),
            Mode::Unaligned => "unaligned".into(),
            Mode::Baseline(_) => "no-edits".into(),
            Mode::Sequence(_) => "sequence".into(),
            Mode::Hybrid => "hybrid".into(),
            Mode::Consensus => "consensus".into(),
        };
        // A single additional rejection can replay an entire wide graph.
        for depth in [7, 3, 1, 15].into_iter().chain(17..=31) {
            if depth > 16 && !matches!(mode, Mode::Sequence(_)) {
                continue;
            }
            let s = simulate_policy(&tokens, prompt, mode, depth, checkpoint, cost);
            let ceiling = steps as f64 / s.calls as f64;
            let positions = s.calls + s.proposed + s.replayed;
            println!(
                "{label} depth={depth} accepted={}/{} calls={}/{steps} positions={positions} constant_cost_ratio={ceiling:.3} width_counts={:?} retries={}",
                s.accepted, s.proposed, s.calls, &s.width[..=depth], s.retries
            );
        }
    }
    Ok(())
}

#[test]
fn reserve_bonus_and_charge_rejected_positions() {
    let s = replay(
        &[1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3, 4, 5, 0, 0],
        11,
        Mode::Suffix(3),
        7,
    );
    assert_eq!((s.accepted, s.proposed, s.calls), (2, 3, 2));
    assert_eq!((s.width[0], s.width[3]), (1, 1));
}

#[test]
fn unique_prefix_has_no_future_leakage() {
    let s = replay(
        &[1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4, 5, 6, 7],
        2,
        Mode::Suffix(3),
        7,
    );
    assert_eq!(s.width[3], 1);
    assert_eq!((s.accepted, s.proposed, s.calls), (3, 3, 8));
}

#[test]
fn consensus_needs_two_past_examples_and_charges_the_bonus() {
    let seq = [1, 2, 3, 4, 5, 6, 7, 8];
    let tokens = seq.repeat(3);
    let few = replay(&tokens[..16], 8, Mode::Consensus, 7);
    assert_eq!((few.proposed, few.accepted, few.calls), (0, 0, 7));
    let many = replay(&tokens, 16, Mode::Consensus, 7);
    assert_eq!((many.proposed, many.accepted, many.calls), (5, 5, 2));
}

#[test]
fn checkpoint_replays_correction_and_charges_both_graphs() {
    let s = simulate(
        &[1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3, 4, 5, 0, 0],
        11,
        Mode::Suffix(3),
        7,
        true,
    );
    assert_eq!(
        (s.calls, s.proposed, s.accepted, s.retries, s.replayed),
        (2, 3, 2, 1, 3)
    );
    assert_eq!(s.width[3], 2);
}

#[test]
fn multiple_records_verify_together_and_replay_a_late_mismatch() {
    let mut ids = [-1; 1110];
    let mut tokens = Vec::new();
    for i in 0..10 {
        ids[i] = 100 + i as i32;
        tokens.extend([1, 2, 3, ids[i], 5, 6]);
    }
    let prompt = 18;
    let mode = Mode::Sequence(&ids);
    let mut prefix = vec![99];
    prefix.extend_from_slice(&tokens);
    let short = simulate(&prefix, prompt + 1, mode, 15, true);
    let long = simulate(&prefix, prompt + 1, mode, 31, true);
    assert!(long.calls < short.calls);
    assert_eq!(long.accepted, long.proposed);
    assert_eq!(long.retries, 0);
    let adaptive = simulate_policy(&prefix, prompt + 1, mode, 31, true, Some(25));
    assert_eq!(adaptive.width, long.width);
    // Break a later increment. The candidate preceding it still has to
    // be verified, and the target correction cannot be counted as accepted.
    prefix[1 + 7 * 6 + 3] = 777;
    let broken = simulate(&prefix, prompt + 1, mode, 31, true);
    assert!(broken.retries > 0);
    assert!(broken.proposed > broken.accepted);
    assert!(broken.replayed > 1);
}

#[test]
#[ignore = "synthetic sequence search timing"]
fn profile_sequence_search() {
    let ids = core::array::from_fn(|i| i as i32);
    for len in [1024, 4096, 16384] {
        let mut x = 7u32;
        let h: Vec<_> = (0..len)
            .map(|_| {
                x = x.wrapping_mul(1664525).wrapping_add(1013904223);
                (x >> 24) as i32 + 2000
            })
            .collect();
        let start = std::time::Instant::now();
        let mut out = [0; 15];
        for j in 0..1000 {
            std::hint::black_box(qrox::nano_copy::sequence(
                &h,
                2000 + j % 256,
                len - 20,
                &ids,
                std::hint::black_box(&mut out),
            ));
        }
        eprintln!("history={len} ns_per_call={}", start.elapsed().as_micros());
    }
}

#[test]
#[ignore]
fn profile_edit() {
    let ids = [-1; 1110];
    let prompt: Vec<i32> = (10000..10956).collect();
    for kind in [
        "replace",
        "insert",
        "delete",
        "unrelated",
        "diverge",
        "false_delete",
    ] {
        let mut totals = [[0usize; 5]; 2];
        for stride in [41, 72, 91] {
            for offset in 0..8 {
                let mut output = prompt[..906].to_vec();
                for i in ((32 + offset)..890).step_by(stride).rev() {
                    let n = 1 + i % 5;
                    let changed = 30000 + i as i32;
                    let values = changed..changed + n as i32;
                    match kind {
                        "replace" => {
                            output.splice(i..i + n, values);
                        }
                        "insert" => {
                            output.splice(i..i, values);
                        }
                        "delete" => {
                            output.drain(i..i + n);
                        }
                        "false_delete" => {
                            // Exactly two matching IDs after a gap, then a new passage.
                            output[i + n + 2..i + n + 10].fill(changed);
                            output.drain(i..i + n);
                        }
                        "diverge" => {
                            output[i] = changed;
                            output[i + 3..i + 18].fill(changed + 1);
                        }
                        _ => {}
                    }
                }
                if kind == "unrelated" {
                    output.iter_mut().for_each(|x| *x += 50000);
                }
                let mut tokens = prompt.clone();
                tokens.extend(output);
                for (t, m) in totals
                    .iter_mut()
                    .zip([Mode::Baseline(&ids), Mode::Sequence(&ids)])
                {
                    let start = std::time::Instant::now();
                    let s = simulate(&tokens, prompt.len(), m, 15, true);
                    for (a, b) in t.iter_mut().zip([
                        s.calls,
                        s.calls + s.proposed + s.replayed,
                        s.retries,
                        s.accepted,
                        start.elapsed().as_micros() as usize,
                    ]) {
                        *a += b;
                    }
                }
            }
        }
        println!("{kind} calls/positions/retries/accepted/us {totals:?}");
        if kind == "false_delete" {
            assert_eq!(&totals[0][..4], &totals[1][..4]);
        }
        if matches!(kind, "replace" | "insert" | "delete") {
            assert!(totals[1][0] < totals[0][0]);
        }
    }
}

#[test]
fn raw_prompt_restart_profiles_early_divergence() {
    let ids = [-1; 1110];
    let mut prompt = vec![1];
    prompt.extend(2000..2032);
    for matched in [3, 4, 5, 6, 7, 8, 31] {
        let mut tokens = prompt.clone();
        tokens.extend(3000..3026);
        tokens.extend_from_slice(&prompt[1..=matched]);
        tokens.extend(4000..4012);
        let base = simulate(&tokens, prompt.len(), Mode::Baseline(&ids), 15, true);
        let trial = simulate(&tokens, prompt.len(), Mode::Sequence(&ids), 15, true);
        let work = |s: &Stats| (s.calls, s.calls + s.proposed + s.replayed, s.retries);
        println!(
            "matched={matched} calls/positions/retries {:?} -> {:?}",
            work(&base),
            work(&trial)
        );
        if matched < 4 {
            assert_eq!(work(&base), work(&trial));
        } else if matched < 7 {
            assert_eq!(trial.retries, base.retries + 1);
            assert!(work(&trial).1 <= work(&base).1 + 4);
        } else {
            assert_eq!(trial.calls + 3, base.calls);
            assert_eq!(work(&trial).1, work(&base).1);
        }
    }
}

#[test]
fn learns_to_trim_repeated_divergences() {
    let mut tokens: Vec<i32> = (1..=80).collect();
    let prompt = tokens.len();
    for i in 0..32 {
        tokens.extend([1, 2, 3, 4, 5, 1000 + i]);
    }
    let fixed = simulate(&tokens, prompt, Mode::Suffix(3), 31, false);
    let learned = simulate_policy(&tokens, prompt, Mode::Suffix(3), 31, false, Some(25));
    assert!(learned.proposed < fixed.proposed);
    assert_eq!(learned.calls + learned.accepted, tokens.len() - prompt - 1);
    assert!(4 * learned.calls + learned.proposed < 4 * fixed.calls + fixed.proposed);
}

#[test]
fn quotation_stops_before_next_instruction_without_checkpoint_replay() {
    let mut tokens: Vec<i32> = (2000..2046).collect();
    tokens.push(1452);
    tokens.extend([3000, 3001, 2008]);
    let prompt = tokens.len();
    tokens.extend_from_within(9..47);
    tokens.extend(4000..4006);
    let s = simulate(&tokens, prompt, Mode::Sequence(&[-1; 1110]), 31, true);
    assert_eq!(
        (s.calls, s.proposed, s.accepted, s.retries),
        (10, 33, 33, 0)
    );
    assert_eq!((s.width[4], s.width[29]), (1, 1));
}

#[test]
#[ignore]
fn profile_field_tail() {
    // Vary spacing between records independently of the suffix length.
    // With variable values every fifth record needs a second token.
    for checkpoint in [false, true] {
        for variable in [false, true] {
            for width in 3..=9 {
                let mut passes = 0;
                let mut rejected = 0;
                let mut calls = 0;
                for seed in 0..24 {
                    let mut tokens = vec![1000, 1001];
                    for r in 0..10 {
                        tokens.extend([101, 102, 200 + r]);
                        if variable && (r + seed) % 5 == 0 {
                            tokens.push(800 + r);
                        }
                        tokens.extend(300..300 + width);
                        tokens.extend([400 + r, 500 + r]);
                        tokens.extend(600..600 + (seed + r) % 4);
                    }
                    let s = simulate(&tokens, 2, Mode::Sequence(&[-1; 1110]), 30, checkpoint);
                    assert_eq!(s.calls + s.accepted, tokens.len() - 3);
                    calls += s.calls;
                    rejected += s.proposed - s.accepted;
                    for (n, count) in s.width.iter().enumerate() {
                        passes += count * (n + 1).div_ceil(8);
                    }
                }
                eprintln!("checkpoint={checkpoint} variable={variable} width={width} calls={calls} passes={passes} rejected={rejected}");
            }
        }
    }
}

#[test]
#[ignore = "profile long exact quotations and edits with checkpoint restore"]
fn profile_long_quote() {
    let costs = std::env::var_os("QROX_REPLAY_HEAD_LOG")
        .map(|p| HeadCosts::parse(&std::fs::read_to_string(p).unwrap()).unwrap());
    let ids = [-1; 1110];
    let prompt: Vec<i32> = (10000..10956).collect();
    for kind in [
        "copy", "replace", "insert", "delete", "break", "late", "stop", "preface", "one_edit",
        "sparse", "excerpt",
    ] {
        let mut counts = [0usize; 257];
        let mut total = [0usize; 6];
        for stride in [41, 72, 91] {
            for offset in 0..8 {
                let mut answer = prompt[offset..offset + 906].to_vec();
                let first = if matches!(kind, "late" | "stop") {
                    stride * 5 + offset * 9
                } else {
                    64 + offset
                };
                for i in (first..890).step_by(stride).rev() {
                    match kind {
                        "replace" | "late" => answer[i] = 40000,
                        "insert" => answer.insert(i, 40000),
                        "delete" => {
                            answer.remove(i);
                        }
                        "break" => answer[i..].fill(30000),
                        "stop" => {
                            for (j, t) in answer[i..].iter_mut().enumerate() {
                                *t = 50000 + j as i32;
                            }
                        }
                        _ => {}
                    }
                }
                match kind {
                    "preface" => answer[..12].fill(30000),
                    "one_edit" => answer[first] = 40000,
                    "sparse" => {
                        for i in (first..890).step_by(stride * 5) {
                            answer[i] = 40000;
                        }
                    }
                    "excerpt" => {
                        answer[..12].fill(30000);
                        for (i, t) in answer[400 + offset * 9..].iter_mut().enumerate() {
                            *t = 50000 + i as i32;
                        }
                    }
                    _ => {}
                }
                let mut tokens = prompt.clone();
                tokens.extend(answer);
                let s = simulate(&tokens, prompt.len(), Mode::Sequence(&ids), 30, true);
                for (w, c) in s.width.iter().enumerate() {
                    counts[w + 1] += c;
                }
                let passes = s
                    .width
                    .iter()
                    .enumerate()
                    .map(|(n, c)| (n + 1).div_ceil(8) * c)
                    .sum::<usize>();
                assert_eq!(s.calls + s.accepted, tokens.len() - prompt.len() - 1);
                for (a, b) in total.iter_mut().zip([
                    s.calls,
                    passes,
                    s.accepted,
                    s.proposed - s.accepted,
                    s.retries,
                    s.replayed,
                ]) {
                    *a += b;
                }
            }
        }
        if let Some(costs) = &costs {
            let (ms, interp, extra) = costs.estimate(&counts);
            println!("{kind} estimated_head_ms={ms:.2} interpolated_positions={interp} extrapolated_positions={extra}");
        }
        println!("{kind} calls/passes/accepted/rejected/retries/replayed {total:?}");
    }
}
