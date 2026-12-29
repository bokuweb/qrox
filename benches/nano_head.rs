//! Compare the original Q8_0 output projection with Rust on pinned Nano rows.
use qrox::q8::{self, Block};
use std::{
    fs::File,
    hint::black_box,
    io::{Read, Seek, SeekFrom},
    time::Instant,
};
#[link(name = "ggml-cpu")]
unsafe extern "C" {
    fn ggml_cpu_init();
    fn ggml_vec_dot_q8_0_q8_0(
        n: i32,
        s: *mut f32,
        bs: usize,
        x: *const Block,
        bx: usize,
        y: *const Block,
        by: usize,
        nrc: i32,
    );
}
fn compare<const N: usize, const K: usize>(w: &[Block]) {
    let rows = w.len() / K;
    let x: Vec<_> = (0..N * K)
        .map(|i| Block {
            scale: (0x2000 + (i % 123) as u16).to_le_bytes(),
            values: std::array::from_fn(|k| (((i * 37 + k * 53) % 255) as i16 - 127) as i8),
        })
        .collect();
    let mut reference = vec![0f32; N * rows];
    let mut y = reference.clone();
    let mut pairs = vec![];
    let mut times = [vec![], vec![]];
    for r in 0..9 {
        for j in [r % 2, 1 - r % 2] {
            let start = Instant::now();
            if j == 0 {
                for (i, row) in w.chunks_exact(K).enumerate() {
                    for (c, input) in x.chunks_exact(K).enumerate() {
                        let v = &mut reference[c * rows + i];
                        // SAFETY: complete K-block rows, disjoint output, single-dot mode.
                        unsafe {
                            ggml_vec_dot_q8_0_q8_0(
                                (K * 32) as i32,
                                v,
                                0,
                                row.as_ptr(),
                                0,
                                input.as_ptr(),
                                0,
                                1,
                            )
                        }
                    }
                }
                black_box(&reference);
            } else {
                // SAFETY: full matrix and N contiguous inputs and outputs.
                unsafe {
                    q8::qrox_nano_wide(w.as_ptr(), x.as_ptr(), y.as_mut_ptr(), rows, N, rows, K)
                }
                black_box(&y);
            }
            if r > 0 {
                times[j].push(start.elapsed().as_secs_f64() * 1000.)
            }
        }
        if r > 0 {
            pairs.push(times[0][r - 1] / times[1][r - 1]);
        }
    }
    let mut max = 0f32;
    for (&a, &b) in reference.iter().zip(&y) {
        let e = (a - b).abs();
        assert!(e <= 1e-4 * (1. + a.abs()), "{a} vs {b}");
        max = max.max(e)
    }
    for t in &mut times {
        t.sort_by(f64::total_cmp)
    }
    pairs.sort_by(f64::total_cmp);
    let median = |v: &[f64]| (v[3] + v[4]) * 0.5;
    println!(
        "rows={rows} n={N} ggml_ms={:.3} rust_ms={:.3} paired={:.3} max_abs={max}",
        median(&times[0]),
        median(&times[1]),
        median(&pairs)
    );
}
fn main() -> std::io::Result<()> {
    let mut file = File::open(std::env::args().nth(1).expect("pinned MXFP4 GGUF"))?;
    // Byte offsets in the pinned MXFP4 GGUF only.
    match std::env::args().nth(2).as_deref() {
        Some("attn_k") => run::<96>(&mut file, 1881574560, 9216),
        Some("attn_out") => run::<128>(&mut file, 2089193280, 3072),
        Some("ffn_down") => run::<384>(&mut file, 1795742496, 3072),
        Some("latent_up") => run::<24>(&mut file, 2994575168, 3072),
        Some("ssm_out") => run::<48>(&mut file, 1765661472, 3072),
        Some("ffn_up") => run::<96>(&mut file, 1835862816, 12288),
        None | Some("head") => run::<96>(&mut file, 19266336, 262144),
        _ => Err(std::io::ErrorKind::InvalidInput.into()),
    }
}
fn run<const K: usize>(file: &mut File, offset: u64, rows: usize) -> std::io::Result<()> {
    file.seek(SeekFrom::Start(offset))?;
    let mut buf = vec![0; rows * K * 34];
    file.read_exact(&mut buf)?;
    const { assert!(std::mem::align_of::<Block>() == 1 && std::mem::size_of::<Block>() == 34) };
    // SAFETY: Block is repr(C), size 34 and byte-aligned. All bit patterns are valid.
    let w = unsafe { std::slice::from_raw_parts(buf.as_ptr().cast::<Block>(), rows * K) };
    unsafe { ggml_cpu_init() }
    compare::<1, K>(w);
    compare::<2, K>(w);
    compare::<3, K>(w);
    compare::<4, K>(w);
    compare::<5, K>(w);
    compare::<6, K>(w);
    compare::<7, K>(w);
    compare::<8, K>(w);
    Ok(())
}
