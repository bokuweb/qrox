//! Only the first layer receives a context-independent token embedding.
//! Retain the projections before convolution, never recurrent state.
use super::Cache;
use qrox::q8::Block;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Mutex};

struct Entry {
    input: Box<[Block]>,
    six: bool,
    ba: [f32; 64],
    qkvz: Box<[f32]>,
}

pub(crate) struct Memo {
    slots: Vec<Option<Entry>>,
    pub single: [usize; 2],
    pub batches: [usize; 2],
}

pub(crate) type Shared = Arc<Mutex<Memo>>;

pub(crate) fn attach(caches: &mut [Cache]) -> Shared {
    let shared = Arc::new(Mutex::new(Memo {
        slots: (0..512).map(|_| None).collect(),
        single: [0; 2],
        batches: [0; 2],
    }));
    for c in caches {
        c.history.memo = Some(shared.clone());
    }
    shared
}

impl Memo {
    fn slot(&self, x: &[Block], six: bool) -> usize {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        six.hash(&mut h);
        x.hash(&mut h);
        h.finish() as usize % self.slots.len()
    }

    pub(super) fn one(
        &mut self,
        x: &[Block],
        ba: &mut [f32; 64],
        qkvz: &mut [f32],
        project: impl FnOnce(&mut [f32; 64], &mut [f32]),
    ) {
        let index = self.slot(x, false);
        if let Some(e) = self.slots[index]
            .as_ref()
            .filter(|e| !e.six && &*e.input == x)
        {
            self.single[1] += 1;
            *ba = e.ba;
            qkvz.copy_from_slice(&e.qkvz);
        } else {
            self.single[0] += 1;
            project(ba, qkvz);
            self.slots[index] = Some(Entry {
                input: x.into(),
                six: false,
                ba: *ba,
                qkvz: qkvz.to_vec().into_boxed_slice(),
            });
        }
    }

    pub(super) fn six(
        &mut self,
        x: &[Block],
        ba: &mut [[f32; 6]; 64],
        qkvz: &mut [[f32; 6]],
        project: impl FnOnce(&mut [[f32; 6]; 64], &mut [[f32; 6]]),
    ) {
        let columns: [&[Block]; 6] = std::array::from_fn(|i| &x[64 * i..][..64]);
        let indices = columns.map(|col| self.slot(col, true));
        let entries = std::array::from_fn::<_, 6, _>(|i| {
            self.slots[indices[i]]
                .as_ref()
                .filter(|e| e.six && &*e.input == columns[i])
        });
        // A partial hit still needs a full weight scan. Keep the original
        // six-column kernel, including its reduction order, on every miss.
        if entries.iter().all(Option::is_some) {
            self.batches[1] += 1;
            let entries = entries.map(Option::unwrap);
            for (r, dst) in ba.iter_mut().enumerate() {
                *dst = entries.map(|e| e.ba[r]);
            }
            for (r, dst) in qkvz.iter_mut().enumerate() {
                *dst = entries.map(|e| e.qkvz[r]);
            }
        } else {
            self.batches[0] += 1;
            project(ba, qkvz);
            for i in 0..6 {
                let slot = &mut self.slots[indices[i]];
                if slot
                    .as_ref()
                    .is_some_and(|e| e.six && &*e.input == columns[i])
                {
                    continue;
                }
                *slot = Some(Entry {
                    input: columns[i].into(),
                    six: true,
                    ba: ba.map(|row| row[i]),
                    qkvz: qkvz.iter().map(|row| row[i]).collect(),
                });
            }
        }
    }
}

#[test]
fn collisions_require_full_key_and_matching_kernel() {
    let shared = attach(&mut []);
    let mut memo = shared.lock().unwrap();
    memo.slots.truncate(1);
    let mut x = vec![
        Block {
            scale: [0; 2],
            values: [0; 32]
        };
        384
    ];
    let mut ba = [0.; 64];
    let mut q = [0.; 2];
    memo.one(&x[..64], &mut ba, &mut q, |_, q| q.fill(7.));
    memo.one(&x[..64], &mut ba, &mut q, |_, _| unreachable!());
    x[63].values[31] = 1;
    memo.one(&x[..64], &mut ba, &mut q, |_, q| q.fill(8.));
    assert_eq!(q, [8.; 2]);
    x[63].values[31] = 0;
    let mut six = [[0.; 6]; 2];
    memo.six(&x, &mut [[0.; 6]; 64], &mut six, |_, q| q.fill([9.; 6]));
    memo.one(&x[..64], &mut ba, &mut q, |_, q| q.fill(10.));
    assert_eq!(q, [10.; 2]);
    assert_eq!(memo.single, [3, 1]);
}

#[test]
#[ignore = "requires QROX_FIRST_SHARD"]
fn profile_gdn_memo() {
    use super::{sample, Index, Layer};
    let mut r = std::io::BufReader::new(
        std::fs::File::open(std::env::var_os("QROX_FIRST_SHARD").unwrap()).unwrap(),
    );
    let idx = Index::scan(&mut r).unwrap();
    let m = Layer::load(&idx, &mut r, 0).unwrap();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .stack_size(8 << 20)
        .build()
        .unwrap();
    for lanes in [0, 1, 6] {
        for hot in [false, true] {
            let mut caches: [Vec<Cache>; 2] = std::array::from_fn(|_| {
                (0..lanes.max(1))
                    .map(|_| Cache {
                        temporal: lanes == 1,
                        ..Default::default()
                    })
                    .collect()
            });
            let shared = attach(&mut caches[1]);
            let mut times: [Vec<f64>; 2] = Default::default();
            for t in 0..45 {
                let xs = std::array::from_fn(|i| sample(if hot { (i + t) % 6 } else { t * 6 + i }));
                let mut outputs = [[[0.; 2048]; 6]; 2];
                for mode in [t % 2, 1 - t % 2] {
                    pool.install(|| {
                        let start = std::time::Instant::now();
                        if lanes == 0 {
                            outputs[mode][0] = m.step(&mut caches[mode][0], &xs[0]);
                        } else {
                            outputs[mode] = m.batch6(&mut caches[mode], &xs);
                        }
                        if t >= 8 {
                            times[mode].push(start.elapsed().as_secs_f64() * 1e6);
                        }
                    });
                }
                let check = |a: &[f32], b: &[f32]| {
                    assert!(a
                        .iter()
                        .zip(b)
                        .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()))
                };
                check(outputs[0].as_flattened(), outputs[1].as_flattened());
                if t % 4 == 0 {
                    for (a, b) in caches[0].iter().zip(&caches[1]) {
                        check(a.history.past.as_flattened(), b.history.past.as_flattened());
                        check(&a.state.0, &b.state.0);
                    }
                }
            }
            let stats = shared.lock().unwrap();
            let counts = if lanes == 0 {
                stats.single
            } else {
                stats.batches
            };
            if hot {
                assert!(counts[1] > 0);
            } else {
                assert_eq!(counts, [45, 0]);
            }
            let median = times.map(|mut v| {
                v.sort_by(f64::total_cmp);
                v[v.len() / 2]
            });
            println!("lanes={lanes} hot={hot} miss_hit={counts:?} median_us={median:?}");
        }
    }
}
