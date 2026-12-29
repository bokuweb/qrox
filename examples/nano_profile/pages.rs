//! Correlate selected experts with page residency before short-batch hints.
use std::collections::BTreeMap;
use std::io::{self, BufRead};

type Key = (String, u32);
#[derive(Default)]
struct Stats {
    steps: u64,
    pairs: u64,
    reused: u64,
    reuse_missing: u64,
    peak: usize,
    up: u64,
    down: u64,
}

fn parse(reader: impl BufRead, expected: usize) -> io::Result<[Stats; 4]> {
    let invalid = || {
        io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid or incomplete Nano page trace",
        )
    };
    let mut stats: [Stats; 4] = Default::default();
    let mut recent = BTreeMap::<Key, u64>::new();
    let mut step = 0;
    let mut rows = BTreeMap::<Key, (u64, u64)>::new();
    for line in reader.lines() {
        let line = line?;
        let mut fields = line.split_ascii_whitespace();
        match fields.next() {
            Some("QROX_NANO_PAGES") => {
                if fields.next() != Some("1") {
                    continue;
                }
                let name = fields.next().ok_or_else(invalid)?.to_owned();
                let mut next = || {
                    fields
                        .next()
                        .and_then(|v| v.parse::<u32>().ok())
                        .ok_or_else(invalid)
                };
                let id = next()?;
                let (up, nu, down, nd, size) = (next()?, next()?, next()?, next()?, next()?);
                if nu == 0
                    || nd == 0
                    || nu > 512
                    || nd > 512
                    || up > nu
                    || down > nd
                    || id >= 512
                    || !size.is_power_of_two()
                    || !(4096..=65536).contains(&size)
                    || fields.next().is_some()
                {
                    return Err(invalid());
                }
                let absent = |n: u32| u64::from(size) * u64::from(n);
                if rows
                    .insert((name, id), (absent(nu - up), absent(nd - down)))
                    .is_some()
                {
                    return Err(invalid());
                }
            }
            Some("QROX_GRAPH_END") => {
                if rows.is_empty() {
                    recent.clear();
                    step = 0;
                    continue;
                }
                if rows.len() != expected {
                    return Err(invalid());
                }
                for (s, depth) in stats.iter_mut().zip([1, 2, 4, 8]) {
                    if step < depth {
                        continue;
                    }
                    s.steps += 1;
                    s.pairs += rows.len() as u64;
                    s.peak = s.peak.max(
                        recent
                            .values()
                            .filter(|&&last| step - last <= depth)
                            .count(),
                    );
                    for (key, &(u, d)) in &rows {
                        s.up += u;
                        s.down += d;
                        if recent.get(key).is_some_and(|&last| step - last <= depth) {
                            s.reused += 1;
                            s.reuse_missing += u + d;
                        }
                    }
                }
                for key in std::mem::take(&mut rows).into_keys() {
                    recent.insert(key, step);
                }
                step += 1;
            }
            _ => {}
        }
    }
    if !rows.is_empty() || stats[0].steps == 0 {
        return Err(invalid());
    }
    Ok(stats)
}

pub(super) fn report(reader: impl BufRead) -> io::Result<()> {
    let rows = parse(reader, 28 * 10)?;
    println!("history steps pairs reuse_pct peak_GiB absent_up_MiB_step absent_down_MiB_step reused_absent_MiB_step");
    for (s, depth) in rows.iter().zip([1, 2, 4, 8]) {
        if s.steps == 0 {
            continue;
        }
        let mib = |b: u64| b as f64 / (1048576.0 * s.steps as f64);
        let peak = s.peak as f64 * 2.0 * 1671168.0 / 1073741824.0;
        println!(
            "{depth} {} {} {:.2} {:.3} {:.3} {:.3} {:.3}",
            s.steps,
            s.pairs,
            100.0 * s.reused as f64 / s.pairs as f64,
            peak,
            mib(s.up),
            mib(s.down),
            mib(s.reuse_missing)
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const A: &str = "QROX_NANO_PAGES 1 blk.3 2 2 3 1 3 4096\n";
    const B: &str = "QROX_NANO_PAGES 1 blk.4 2 3 3 0 3 4096\n";
    const END: &str = "QROX_GRAPH_END\n";

    #[test]
    fn reuse_depends_on_layer_and_continuous_single_steps() {
        let log = format!(
            "{A}{END}{B}{END}{A}{END}QROX_NANO_PAGES 2 blk.3 2 0 3 0 3 4096\n{END}{A}{END}{A}{END}"
        );
        let [one, two, four, _] = parse(log.as_bytes(), 1).unwrap();
        assert_eq!((one.steps, one.reused, one.peak), (3, 1, 1));
        assert_eq!(
            (one.up, one.down, one.reuse_missing),
            (8192, 7 * 4096, 3 * 4096)
        );
        assert_eq!((two.steps, two.reused, two.peak), (1, 1, 2));
        assert_eq!(four.steps, 0);
    }

    #[test]
    fn rejects_partial_duplicate_or_failed_samples() {
        let prefix = format!("{A}{END}{A}{END}");
        for bad in [
            A.to_string(),
            format!("{A}{A}{END}"),
            A.replace("2 3 1", "-1 3 1"),
            A.replace("2 3 1", "4 3 1"),
        ] {
            assert!(parse(format!("{prefix}{bad}").as_bytes(), 1).is_err());
        }
        assert!(parse(prefix.as_bytes(), 2).is_err());
    }
}
