//! One routed branch, with pre-normalized synthetic input and unit router scale.
use super::gguf::Index;
use qrox::{
    q45,
    q6::{self, Input},
};
use std::{
    hint::black_box,
    io::{self, Read, Seek},
    time::Instant,
};

fn quant(x: &[f32; 256]) -> Input {
    let max = x
        .iter()
        .copied()
        .fold(0f32, |a, v| if v.abs() > a.abs() { v } else { a });
    if max == 0. {
        return Input::new(0., [0; 256]);
    }
    let scale = -127. / max;
    Input::new(
        scale.recip(),
        x.map(|v| (v * scale).round_ties_even() as i8),
    )
}
fn select(mut logits: [(usize, f32); 256]) -> [(usize, f32); 8] {
    logits.select_nth_unstable_by(8, |a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    let mut top: [(usize, f32); 8] = logits[..8].try_into().unwrap();
    top.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    let max = top[0].1;
    let sum = top
        .iter_mut()
        .map(|(_, v)| {
            *v = (*v - max).exp();
            *v
        })
        .sum::<f32>();
    for (_, v) in &mut top {
        *v /= sum;
    }
    top
}
fn route(w: &[f32], x: &[f32; 2048]) -> [(usize, f32); 8] {
    select(std::array::from_fn(|i| {
        let row = &w[i * 2048..(i + 1) * 2048];
        let mut partial = [0f32; 8];
        for (a, b) in row.as_chunks::<8>().0.iter().zip(x.as_chunks::<8>().0) {
            for j in 0..8 {
                partial[j] += a[j] * b[j];
            }
        }
        (i, partial.iter().sum())
    }))
}
struct Matrix(u32, Vec<u8>);
impl Matrix {
    fn apply(&self, x: &[Input], y: &mut [f32]) {
        assert!(match self.0 {
            23 => qrox::iq4::matvec(&self.1, x, y),
            12 => q45::matvec::<144>(&self.1, x, y),
            13 => q45::matvec::<176>(&self.1, x, y),
            14 => q6::matvec::<false>(&self.1, x, y),
            _ => false,
        });
    }
}
type Pair = Vec<[f32; 2048]>;
struct Worker {
    send: std::sync::mpsc::SyncSender<([Input; 8], Pair)>,
    recv: std::sync::mpsc::Receiver<Pair>,
}
fn run(q: &[Input; 8], batch: &[[Matrix; 3]], outputs: &mut [[f32; 2048]]) {
    for ([gate, up, down], y) in batch.iter().zip(outputs) {
        let (mut a, mut b) = ([0.; 512], [0.; 512]);
        gate.apply(q, &mut a);
        up.apply(q, &mut b);
        for (g, u) in a.iter_mut().zip(b) {
            *g = *g / (1. + (-*g).exp()) * u;
        }
        let h = a.as_chunks::<256>().0;
        down.apply(&[quant(&h[0]), quant(&h[1])], y);
    }
}
fn execute(
    weights: &[[Matrix; 3]],
    top: &[(usize, f32); 8],
    x: &[f32; 2048],
    workers: &[Worker],
    outputs: &mut [Pair; 4],
) -> [f32; 2048] {
    let input = x.as_chunks::<256>().0;
    let q: [Input; 8] = std::array::from_fn(|i| quant(&input[i]));
    if workers.is_empty() {
        for (w, buf) in weights.as_chunks::<2>().0.iter().zip(outputs.iter_mut()) {
            run(&q, w, buf);
        }
    } else {
        for (worker, buf) in workers.iter().zip(&mut outputs[1..]) {
            worker.send.send((q, std::mem::take(buf))).unwrap();
        }
        run(&q, &weights[..2], &mut outputs[0]);
        for (worker, buf) in workers.iter().zip(&mut outputs[1..]) {
            *buf = worker.recv.recv().unwrap();
        }
    }
    // Preserve summation order even when workers complete out of order.
    let mut out = [0.; 2048];
    for (y, &(_, p)) in outputs.iter().flatten().zip(top) {
        for (v, t) in out.iter_mut().zip(y) {
            *v += t * p;
        }
    }
    out
}
pub fn profile(
    r: &mut (impl Read + Seek),
    idx: &Index,
    layer: u32,
    full: bool,
) -> io::Result<([usize; 8], [f32; 2048])> {
    if layer >= 40 {
        return Err(io::ErrorKind::InvalidInput.into());
    }
    let start = Instant::now();
    let shared = if full {
        Some(super::shared::Shared::load(idx, r, layer)?)
    } else {
        None
    };
    let (_, data) = idx.load(
        r,
        &format!("blk.{layer}.ffn_gate_inp.weight"),
        None,
        [2048, 256, 1, 1],
    )?;
    let router: Vec<_> = data
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect();
    let x = std::array::from_fn(|i| ((i * 7919 % 4093) as f32 - 2046.) / 1182.);
    let ids = route(&router, &x);
    let mut weights = Vec::new();
    for (id, _) in ids {
        let mut read = |part: &str, cols, rows| {
            idx.load(
                r,
                &format!("blk.{layer}.ffn_{part}_exps.weight"),
                Some(id as u64),
                [cols, rows, 256, 1],
            )
            .map(|(k, w)| Matrix(k, w))
        };
        weights.push([
            read("gate", 2048, 512)?,
            read("up", 2048, 512)?,
            read("down", 512, 2048)?,
        ]);
    }
    let load = start.elapsed();
    let mut times = [Vec::new(), Vec::new(), Vec::new()];
    let mut buffers = std::array::from_fn(|_| vec![[0.; 2048]; 2]);
    let mut reference = execute(&weights, &ids, &x, &[], &mut buffers);
    if let Some(s) = &shared {
        s.add(&x, &mut reference);
    }
    assert!(reference.iter().all(|v| v.is_finite()));
    std::thread::scope(|scope| {
        let mut workers = Vec::new();
        for batch in weights[2..].as_chunks::<2>().0 {
            let (send, rx) = std::sync::mpsc::sync_channel::<([Input; 8], Pair)>(1);
            let (tx, recv) = std::sync::mpsc::sync_channel(1);
            workers.push(Worker { send, recv });
            scope.spawn(move || {
                while let Ok((q, mut buf)) = rx.recv() {
                    run(&q, batch, &mut buf);
                    if tx.send(buf).is_err() {
                        break;
                    }
                }
            });
        }
        for i in 0..23 {
            let start = Instant::now();
            let top = route(black_box(&router), black_box(&x));
            let routed = start.elapsed();
            assert_eq!(top, ids);
            if i >= 2 {
                times[0].push(routed);
            }
            for j in [i % 2, 1 - i % 2] {
                let w = black_box(&weights);
                let start = Instant::now();
                let mut y = execute(
                    w,
                    &top,
                    &x,
                    if j == 0 { &[] } else { &workers },
                    &mut buffers,
                );
                if let Some(s) = &shared {
                    s.add(&x, &mut y);
                }
                let elapsed = start.elapsed();
                assert_eq!(y, reference);
                if i >= 2 {
                    times[j + 1].push(elapsed);
                }
            }
        }
    });
    let [route, experts, parallel] = times.map(|mut t| {
        t.sort_unstable();
        t[10].as_secs_f64() * 1e6
    });
    println!("layer={layer} shared={full} kinds={:?} ids={:?} bytes={} load_ms={:.2} route_us={route:.2} experts_us={experts:.2} four_threads_us={parallel:.2} l2={:.6}",weights[0].each_ref().map(|m|m.0),ids.map(|t|t.0),data.len()+if full{3*2048*512/32*34+2048*4}else{0}+weights.iter().flatten().map(|m|m.1.len()).sum::<usize>(),load.as_secs_f64()*1e3,reference.iter().map(|v|v*v).sum::<f32>().sqrt());
    Ok((ids.map(|v| v.0), reference))
}
#[test]
fn tie_and_scale() {
    let top = select(std::array::from_fn(|i| (i, 1000.)));
    assert_eq!(top, std::array::from_fn(|i| (i, 0.125)));
    assert_eq!(quant(&[0.; 256]).sums, [0; 16]);
    let mut x = [0.; 256];
    x[0] = -2.;
    x[1] = 2.;
    x[2] = 1.;
    let q = quant(&x);
    assert_eq!(&q.q[..3], &[-127, 127, 64]);
    assert_eq!(q.sums[0], 64);
}

#[test]
fn normalized_top_eight() {
    let top = select(std::array::from_fn(|i| (i, i as f32)));
    assert_eq!(top.map(|v| v.0), [255, 254, 253, 252, 251, 250, 249, 248]);
    assert!((top.iter().map(|v| v.1).sum::<f32>() - 1.).abs() < 1e-6);
    assert!((top[0].1 / top[1].1 - std::f32::consts::E).abs() < 1e-6);
}
