//! Read-only streaming throughput. One shared barrier per pass, no timed allocations.
use serde_json::json;
use std::{hint::black_box, sync::Barrier, time::Instant};

#[inline(never)]
fn scan(words: &[u64]) -> u64 {
    words.iter().copied().fold(0, u64::wrapping_add)
}

fn measure(mib: usize, threads: usize, reps: usize) -> Vec<f64> {
    let words = mib * 131072 / threads;
    let gate = Barrier::new(threads + 1);
    std::thread::scope(|s| {
        for id in 0..threads {
            let gate = &gate;
            s.spawn(move || {
                // First-touch on the reader. Different contents avoid duplicate pages.
                let data: Vec<_> = (0..words as u64)
                    .map(|i| i + id as u64 * words as u64)
                    .collect();
                let expected = scan(black_box(&data));
                gate.wait();
                for _ in 0..reps {
                    gate.wait();
                    let sum = scan(black_box(&data));
                    black_box(sum);
                    gate.wait();
                    assert_eq!(sum, expected);
                }
            });
        }
        let mut rates = Vec::with_capacity(reps);
        gate.wait();
        for _ in 0..reps {
            let t = Instant::now();
            gate.wait();
            gate.wait();
            rates.push((threads * words * 8) as f64 / t.elapsed().as_secs_f64() / 1e9);
        }
        rates
    })
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let mib = args.next().as_deref().unwrap_or("8192").parse::<usize>()?;
    let reps = args.next().as_deref().unwrap_or("9").parse::<usize>()?;
    if !(1..=65536).contains(&mib) || !(3..=101).contains(&reps) || reps % 2 == 0 {
        return Err("expected 1..65536 MiB and odd 3..101 samples".into());
    }
    let counts: Vec<_> = args.map(|a| a.parse::<usize>()).collect::<Result<_, _>>()?;
    for &threads in if counts.is_empty() {
        &[1, 4, 8, 16, 32][..]
    } else {
        &counts
    } {
        if !(1..=256).contains(&threads) {
            return Err("expected 1..256 workers".into());
        }
        let rates = measure(mib, threads, reps);
        let mut sorted = rates.clone();
        sorted.sort_by(f64::total_cmp);
        println!(
            "{}",
            json!({"arch":std::env::consts::ARCH,"threads":threads,"bytes":mib*131072/threads*threads*8,"read_GB_s":sorted[reps/2],"samples_GB_s":rates})
        );
    }
    Ok(())
}

#[test]
fn reads_tails_and_handles_non_power_of_two_worker_counts() {
    assert_eq!(scan(&[u64::MAX, 2, 5]), 6);
    let rates = measure(1, 3, 3);
    assert_eq!(rates.len(), 3);
    assert!(rates.iter().all(|x| x.is_finite() && *x > 0.));
}
