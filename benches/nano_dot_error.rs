//! Scalar check of the two accumulation orders, with real output weights
//! from the same pinned GGUF as nano_head and deterministic synthetic inputs.
use qrox::q8::half;
use std::io::{Read, Seek, SeekFrom};
fn main() -> std::io::Result<()> {
    let mut f = std::fs::File::open(std::env::args().nth(1).expect("pinned MXFP4 GGUF"))?;
    f.seek(SeekFrom::Start(19266336))?;
    let mut seed = 42u32;
    let x: [[_; 32]; 96] = std::array::from_fn(|_| {
        std::array::from_fn(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            ((seed >> 16) % 255) as i32 - 127
        })
    });
    let mut reader = std::io::BufReader::with_capacity(1024 * 1024, f);
    let mut max = 0f32;
    let mut sq = 0f64;
    let mut scores = [Vec::new(), Vec::new()];
    for row in 0..262144 {
        let mut w = [0; 96 * 34];
        reader.read_exact(&mut w)?;
        let mut sums = [0f32; 8];
        let mut dot = 0f32;
        for (k, b) in w.chunks_exact(34).enumerate() {
            let scale =
                half([b[0], b[1]]) * half((0x2000u16 + (k as u16 * 73) % 3072).to_le_bytes());
            let mut total = 0;
            for (i, s) in sums.iter_mut().enumerate() {
                let mut part = 0;
                for j in i * 4..i * 4 + 4 {
                    part += b[2 + j] as i8 as i32 * x[k][j];
                }
                *s = (part as f32).mul_add(scale, *s);
                total += part;
            }
            dot = (total as f32).mul_add(scale, dot);
        }
        let h = |i: usize| sums[i] + sums[i + 4];
        let lanes = (h(0) + h(2)) + (h(1) + h(3));
        let d = (dot - lanes).abs();
        assert!(d.is_finite());
        max = max.max(d);
        sq += f64::from(d).powi(2);
        scores[0].push((lanes, row));
        scores[1].push((dot, row));
    }
    let [a, b] = scores.map(|mut v| {
        v.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        v[..10].iter().map(|p| p.1).collect::<Vec<_>>()
    });
    println!(
        "max_abs={max:e} rms={:e} top1_match={} top10_overlap={}/10",
        (sq / 262144.).sqrt(),
        a[0] == b[0],
        a.iter().filter(|i| b.contains(i)).count()
    );
    Ok(())
}
