//! Optional real-weight correctness harness. Only this binary links to ggml.
#![allow(dead_code)]
#[path = "../src/bin/qrox/gguf.rs"]
mod gguf;
#[path = "../src/bin/qrox/moe.rs"]
mod moe;
#[path = "../src/bin/qrox/shared.rs"]
mod shared;
use qrox::{q6::Input, q8::Block};
use std::{
    fs::File,
    io::{self, BufReader},
};
type Dot = unsafe extern "C" fn(i32, *mut f32, usize, *const u8, usize, *const u8, usize, i32);
macro_rules! dots{($($name:ident),*)=>{extern "C"{
$(fn $name(n:i32,out:*mut f32,bs:usize,w:*const u8,bx:usize,x:*const u8,by:usize,nrc:i32);)*
}}}
dots!(
    ggml_vec_dot_iq4_xs_q8_K,
    ggml_vec_dot_q4_K_q8_K,
    ggml_vec_dot_q5_K_q8_K,
    ggml_vec_dot_q6_K_q8_K,
    ggml_vec_dot_q8_0_q8_0
);
extern "C" {
    fn ggml_cpu_init();
    fn quantize_row_q8_K_ref(x: *const f32, y: *mut Input, k: i64);
    fn quantize_row_q8_0_ref(x: *const f32, y: *mut Block, k: i64);
}
fn project(kind: u32, w: &[u8], x: &[f32]) -> Vec<f32> {
    let (size, dot): (usize, Dot) = match kind {
        23 => (136, ggml_vec_dot_iq4_xs_q8_K),
        12 => (144, ggml_vec_dot_q4_K_q8_K),
        13 => (176, ggml_vec_dot_q5_K_q8_K),
        14 => (210, ggml_vec_dot_q6_K_q8_K),
        8 => (34 * 8, ggml_vec_dot_q8_0_q8_0),
        _ => panic!("unsupported type"),
    };
    assert!(matches!(x.len(), 512 | 2048));
    let stride = size * (x.len() / 256);
    assert_eq!(w.len(), size * 4096);
    let mut q = vec![Input::new(0., [0; 256]); x.len() / 256];
    let mut b = vec![
        Block {
            scale: [0; 2],
            values: [0; 32]
        };
        x.len() / 32
    ];
    // Both buffers have a whole number of correctly aligned ABI blocks.
    let p = unsafe {
        if kind == 8 {
            quantize_row_q8_0_ref(x.as_ptr(), b.as_mut_ptr(), x.len() as i64);
            b.as_ptr().cast()
        } else {
            quantize_row_q8_K_ref(x.as_ptr(), q.as_mut_ptr(), x.len() as i64);
            q.as_ptr().cast()
        }
    };
    w.chunks_exact(stride)
        .map(|row| {
            let mut y = 0.;
            unsafe {
                dot(x.len() as i32, &mut y, 0, row.as_ptr(), 0, p, 0, 1);
            }
            y
        })
        .collect()
}
fn main() -> io::Result<()> {
    unsafe {
        ggml_cpu_init();
    }
    let mut r = BufReader::new(File::open(std::env::args().nth(1).unwrap())?);
    let idx = gguf::Index::scan(&mut r)?;
    let x: [f32; 2048] = std::array::from_fn(|i| ((i * 7919 % 4093) as f32 - 2046.) / 1182.);
    let score = |row: &[u8]| {
        row.as_chunks::<4>()
            .0
            .iter()
            .zip(&x)
            .map(|(w, &v)| f32::from_le_bytes(*w) as f64 * v as f64)
            .sum::<f64>()
    };
    for layer in 0..40 {
        let (ids, actual) = moe::profile(&mut r, &idx, layer, true)?;
        let name = |s: &str| format!("blk.{layer}.ffn_{s}.weight");
        let (_, router) = idx.load(&mut r, &name("gate_inp"), None, [2048, 256, 1, 1])?;
        let mut ranks: Vec<_> = router.chunks_exact(8192).map(score).enumerate().collect();
        ranks.sort_by(|a, b| b.1.total_cmp(&a.1));
        let top = &ranks[..8];
        assert!(top.iter().map(|v| v.0).eq(ids), "router layer {layer}");
        let sum = top.iter().map(|t| (t.1 - top[0].1).exp()).sum::<f64>();
        let (_, gate) = idx.load(&mut r, &name("gate_inp_shexp"), None, [2048, 1, 1, 1])?;
        let mut expected = [0f32; 2048];
        for (id, p) in top
            .iter()
            .map(|&(i, z)| (Some(i as u64), (z - top[0].1).exp() / sum))
            .chain([(None, 1. / (1. + (-score(&gate)).exp()))])
        {
            let mut mm = |s: &str, v: &[f32]| -> io::Result<Vec<f32>> {
                let width = v.len() as u64;
                let rows = 1048576 / width;
                if id.is_some() {
                    let (kind, w) = idx.load(
                        &mut r,
                        &name(&format!("{s}_exps")),
                        id,
                        [width, rows, 256, 1],
                    )?;
                    Ok(project(kind, &w, v))
                } else {
                    let w = idx.q8(&mut r, &name(&format!("{s}_shexp")))?;
                    assert_eq!((w.width, w.rows), (width as usize, rows as usize));
                    let raw = unsafe {
                        std::slice::from_raw_parts(w.blocks.as_ptr().cast(), w.blocks.len() * 34)
                    };
                    Ok(project(8, raw, v))
                }
            };
            let mut a = mm("gate", &x)?;
            for (v, u) in a.iter_mut().zip(mm("up", &x)?) {
                *v = *v / (1. + (-*v).exp()) * u;
            }
            for (dst, y) in expected.iter_mut().zip(mm("down", &a)?) {
                *dst += y * p as f32;
            }
        }
        let mut peak = 0f32;
        let mut err = 0.;
        let mut norm = 0.;
        for (a, b) in actual.into_iter().zip(expected) {
            assert!(a.is_finite() && b.is_finite());
            peak = peak.max((a - b).abs());
            err += (a - b) * (a - b);
            norm += b * b;
        }
        let rel = (err / norm).sqrt();
        println!("check layer={layer} max_abs={peak:.8} relative_l2={rel:.8}");
        assert!(rel < 1e-4, "layer {layer}");
    }
    Ok(())
}
