//! Recurrent block from the post-PLE residual to the post-FFN residual.
use super::{
    gdn,
    gguf::{Index, Matrix},
    moe,
    shared::quant,
};
#[cfg(feature = "runtime")]
use crate::parallel::{matvec, matvec6};
#[cfg(not(feature = "runtime"))]
use qrox::q8::{matvec, matvec6};
use std::{
    io::{self, Read, Seek},
    time::Instant,
};

#[derive(Clone, Copy)]
enum Schedule {
    Independent,
    #[cfg(feature = "runtime")]
    Shared,
    #[cfg(feature = "runtime")]
    Tail {
        parallel_mix: bool,
        finished: [bool; 6],
        projection_width: usize,
    },
    #[cfg(feature = "runtime")]
    Grouped {
        parallel_mix: bool,
    },
}
pub type Residual = [[f32; 2048]; 4];

// Four independent accumulators keep each stream's f32 product and
// left-to-right f64 sum identical to the serial reduction.
#[cfg(any(test, feature = "runtime"))]
fn rms4(rows: &Residual) -> [f64; 4] {
    let mut sums = [0.; 4];
    for j in 0..2048 {
        for i in 0..4 {
            let v = rows[i][j];
            sums[i] += (v * v) as f64;
        }
    }
    sums
}

// Compute the same rounded mean as a left-to-right f64 sum of f32 squares.
// The 16 independent lanes let LLVM vectorize conversion and accumulation.
#[cfg(any(test, feature = "runtime"))]
#[inline]
fn mix_mean(stream: &[f32; 2048], lanes: bool) -> f32 {
    if lanes {
        let mut sum = [0.0f64; 16];
        for row in stream.as_chunks::<16>().0 {
            for i in 0..16 {
                sum[i] += (row[i] * row[i]) as f64;
            }
        }
        let mean = sum.into_iter().sum::<f64>() / 2048.;
        // All terms are nonnegative, and division by 2048 is exact. Each
        // reduction has <=2048 roundings (unit roundoff 2^-53), so 2^-40
        // covers both error bounds plus rounding the interval endpoints.
        const MARGIN: f64 = 1.0 / (1u64 << 40) as f64;
        let lo = (mean * (1. - MARGIN)) as f32;
        let hi = (mean * (1. + MARGIN)) as f32;
        if lo == hi {
            return lo;
        }
    }
    (stream.iter().map(|v| (*v * *v) as f64).sum::<f64>() / 2048.) as f32
}

#[test]
fn mix_mean_matches_serial_at_rounding_boundaries() {
    let check = |row: &[f32; 2048]| {
        let expected = (row.iter().map(|&x| (x * x) as f64).sum::<f64>() / 2048.) as f32;
        assert_eq!(mix_mean(row, true).to_bits(), expected.to_bits());
    };
    for v in [0., f32::MIN_POSITIVE, f32::MAX, 1., -1.] {
        check(&[v; 2048]);
    }
    // Exactly halfway between adjacent f32 sums, then add a term that
    // disappears after 1.0 in serial order but survives in another lane.
    let mut row = [0.; 2048];
    row[0] = 1.;
    row[1] = 2f32.powi(-12);
    check(&row);
    for x in &mut row[2..16] {
        *x = 2f32.powi(-27);
    }
    check(&row);
    let mut state = 7u32;
    for _ in 0..128 {
        for x in &mut row {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            *x = f32::from_bits(((60 + state % 120) << 23) | (state & 0x7fffff));
        }
        check(&row);
    }
}

#[test]
fn rms4_stream_order() {
    let rows: Residual = std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            let v = ((i * 2039 + j * 31) % 109) as f32 - 54.;
            v * 2f32.powi((j % 23) as i32 - 10)
        })
    });
    assert_eq!(
        rms4(&rows),
        rows.each_ref()
            .map(|row| row.iter().map(|v| (v * v) as f64).sum::<f64>())
    );
}
#[cfg(feature = "runtime")]
thread_local! {
    pub static COMPACT_PAIR: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub static PAIR_BLOCKS: std::cell::Cell<usize> = const {std::cell::Cell::new(0)};
    pub static TRIM_RESIDUAL: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub static SKIPPED_RESIDUALS: std::cell::Cell<usize> = const {std::cell::Cell::new(0)};
    pub static TRIM_SUFFIX: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub static HC_PAIR_DOWN: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub static HC_SHORT: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub static HC_SHORT_HITS: std::cell::Cell<[usize; 3]> = const {std::cell::Cell::new([0; 3])};
    pub static HC_PAIR_HITS: std::cell::Cell<usize> = const {std::cell::Cell::new(0)};
    pub static MIX_RMS_LANES: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub static REUSE_MIX: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub static MIX_HITS: std::cell::Cell<usize> = const {std::cell::Cell::new(0)};
    static MIX_BUFFERS: std::cell::Cell<Option<(Vec<f32>, Vec<qrox::q8::Block>)>> = const {std::cell::Cell::new(None)};
    pub static LIVE_MIX: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub static HC_RMS4: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub static MIX_STREAMS: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub static GATE2_CALLS: std::cell::Cell<usize> = const {std::cell::Cell::new(0)};
    pub static DUAL_GATE: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub static DUAL_GATE_CALLS: std::cell::Cell<usize> = const {std::cell::Cell::new(0)};
    pub static DIRECT_GATE2: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub static FUSE_GATE2: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub static GATE34_CALLS: std::cell::Cell<usize> = const {std::cell::Cell::new(0)};
    pub static FUSE_GATE34: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub static FUSE_GATE6: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub static FUSE_GATE: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
}
#[cfg(all(
    feature = "runtime",
    target_arch = "x86_64",
    target_feature = "avx512vnni",
    target_feature = "avx512vl",
    target_feature = "f16c",
    target_feature = "fma"
))]
#[derive(Default)]
struct MixPanels {
    six: bool,
    enabled: bool,
    down: Vec<qrox::q8::Panel16<256>>,
    up: Vec<qrox::q8::Panel16<8>>,
}

struct Mix {
    #[cfg(all(
        feature = "runtime",
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512vl",
        target_feature = "f16c",
        target_feature = "fma"
    ))]
    panels: MixPanels,
    norm: Vec<f32>,
    down: Matrix,
    up: Matrix,
}
// The draft model consumes the target's post-mix attention inputs in
// causal order. Let the decoder observe those inputs before residual updates.
type Tap<'a> = Option<&'a mut dyn FnMut(&[Branch])>;
struct Branch {
    input: [f32; 2048],
    inject: [f32; 4],
}
fn sigmoid(x: f32) -> f32 {
    (1. + (-x).exp()).recip()
}

pub(super) fn multiply<const N: usize>(matrix: &Matrix, x: &[f32]) -> Vec<[f32; N]> {
    assert_eq!(x.len(), N * matrix.width);
    let mut out = vec![[0.; N]; matrix.rows];
    multiply_into(&matrix.blocks, x, &mut out);
    out
}

pub(super) fn multiply_into<const N: usize>(
    weights: &[qrox::q8::Block],
    x: &[f32],
    out: &mut [[f32; N]],
) {
    multiply_quantized_into(weights, &quantize_input(x), out);
}

pub(super) fn quantize_input(x: &[f32]) -> Vec<qrox::q8::Block> {
    x.as_chunks::<32>().0.iter().map(quant).collect()
}

pub(super) fn multiply_quantized_into<const N: usize>(
    weights: &[qrox::q8::Block],
    blocks: &[qrox::q8::Block],
    out: &mut [[f32; N]],
) {
    #[cfg(feature = "runtime")]
    if (2..=5).contains(&N) {
        assert!(crate::parallel::matvec_tail(weights, blocks, out));
        return;
    }
    assert!(N == 1 || N == 6);
    if N == 6 {
        assert!(matvec6(
            weights,
            blocks,
            out.as_flattened_mut().as_chunks_mut::<6>().0
        ));
    } else {
        assert!(matvec(weights, blocks, out.as_flattened_mut()));
    }
}
impl Mix {
    #[cfg(all(
        feature = "runtime",
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512vl",
        target_feature = "f16c",
        target_feature = "fma"
    ))]
    fn pack16(&mut self, enabled: bool, six: bool) -> usize {
        use rayon::prelude::*;
        assert!(!self.up.blocks.is_empty() || (enabled && six));
        self.panels.enabled = enabled;
        self.panels.six = six;
        if !(enabled || six) || !self.panels.up.is_empty() {
            return 0;
        }
        // The optional four injection rows stay in their original layout.
        self.panels.down = self.down.blocks[..256 * 256]
            .par_chunks_exact(16 * 256)
            .map(qrox::q8::Panel16::pack)
            .collect();
        self.panels.up = self
            .up
            .blocks
            .par_chunks_exact(16 * 8)
            .map(qrox::q8::Panel16::pack)
            .collect();
        std::mem::size_of_val(self.panels.down.as_slice())
            + std::mem::size_of_val(self.panels.up.as_slice())
    }

    // Once both widths have panels, the only raw rows still used by
    // either projection are the four injection coefficients.
    #[cfg(all(
        feature = "runtime",
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512vl",
        target_feature = "f16c",
        target_feature = "fma"
    ))]
    fn release_raw(&mut self) -> usize {
        if !self.panels.enabled || !self.panels.six || self.up.blocks.is_empty() {
            return 0;
        }
        let up = std::mem::take(&mut self.up.blocks);
        self.down.blocks = crate::gguf::Blocks::Owned(self.down.blocks[256 * 256..].to_vec());
        std::mem::size_of_val(&up[..]) + 256 * 256 * std::mem::size_of::<qrox::q8::Block>()
    }

    #[cfg(all(
        feature = "runtime",
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512vl",
        target_feature = "f16c",
        target_feature = "fma"
    ))]
    fn injection_rows(&self) -> &[qrox::q8::Block] {
        let n = (self.down.rows - 256) * 256;
        &self.down.blocks[self.down.blocks.len() - n..]
    }

    fn load(r: &mut (impl Read + Seek), idx: &Index, layer: u32, kind: &str) -> io::Result<Self> {
        let name = |part: &str| format!("blk.{layer}.hc_{kind}_{part}.weight");
        let (_, raw) = idx.load(r, &name("norm"), None, [8192, 1, 1, 1])?;
        let norm = raw
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect();
        let down = idx.q8(r, &name("down_inject"))?;
        let up = idx.q8(r, &name("up"))?;
        if (down.width, down.rows, up.width, up.rows) != (8192, 260, 256, 8192) {
            return Err(io::ErrorKind::InvalidData.into());
        }
        Ok(Self::new(norm, down, up))
    }
    // An output mixer has no injection rows.
    fn load_output(idx: &Index, r: &mut (impl Read + Seek), prefix: &str) -> io::Result<Self> {
        let (_, raw) = idx.load(r, &format!("{prefix}_norm.weight"), None, [8192, 1, 1, 1])?;
        let head = Self::new(
            raw.as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(f32::from_le_bytes)
                .collect(),
            idx.q8(r, &format!("{prefix}_down.weight"))?,
            idx.q8(r, &format!("{prefix}_up.weight"))?,
        );
        if (head.down.width, head.down.rows, head.up.width, head.up.rows) != (8192, 256, 256, 8192)
        {
            return Err(io::ErrorKind::InvalidData.into());
        }
        Ok(head)
    }
    fn new(norm: Vec<f32>, down: Matrix, up: Matrix) -> Self {
        Self {
            #[cfg(all(
                feature = "runtime",
                target_arch = "x86_64",
                target_feature = "avx512vnni",
                target_feature = "avx512vl",
                target_feature = "f16c",
                target_feature = "fma"
            ))]
            panels: Default::default(),
            norm,
            down,
            up,
        }
    }
    #[cfg(feature = "runtime")]
    fn both_widths(&self) -> bool {
        #[cfg(all(
            feature = "runtime",
            target_arch = "x86_64",
            target_feature = "avx512vnni",
            target_feature = "avx512vl",
            target_feature = "f16c",
            target_feature = "fma"
        ))]
        if self.panels.enabled && self.panels.six {
            return true;
        }
        false
    }

    #[cfg(feature = "runtime")]
    fn panel_prefix(width: usize) -> bool {
        match width {
            2 => HC_PAIR_DOWN.get(),
            3..=5 => HC_SHORT.get(),
            _ => false,
        }
    }

    #[cfg(feature = "runtime")]
    fn can_mix_prefix(&self, width: usize) -> bool {
        (2..6).contains(&width) && (!self.both_widths() || Self::panel_prefix(width))
    }

    fn mix<const N: usize>(
        &self,
        residual: &[impl std::borrow::Borrow<Residual> + Sync; N],
    ) -> [Branch; N] {
        #[cfg(feature = "runtime")]
        // With both widths packed the raw matrices may already be gone.
        // This also covers single-worker runs and serial tail generation.
        if self.both_widths() || (N == 1 && MIX_STREAMS.get() && crate::parallel::active()) {
            return self.mix_parallel(residual);
        }
        let mut normed = Vec::with_capacity(8192 * N);
        for streams in residual {
            let streams = streams.borrow();
            #[cfg(feature = "runtime")]
            let sums = HC_RMS4.get().then(|| rms4(streams));
            #[cfg(not(feature = "runtime"))]
            let sums: Option<[f64; 4]> = None;
            for (i, (stream, weights)) in
                streams.iter().zip(self.norm.chunks_exact(2048)).enumerate()
            {
                let ss = sums.map_or_else(
                    || stream.iter().map(|v| (*v * *v) as f64).sum::<f64>(),
                    |v| v[i],
                );
                let inv = ((ss / 2048.) as f32 + 1e-6).sqrt().recip();
                normed.extend(stream.iter().zip(weights).map(|(x, w)| x * inv * w));
            }
        }
        let low = multiply::<N>(&self.down, &normed);
        self.finish(&normed, &low, false)
    }
    #[cfg(feature = "runtime")]
    fn mix_prefix<R: std::borrow::Borrow<Residual> + Sync>(
        &self,
        res: &[R; 6],
        width: usize,
        parallel: bool,
    ) -> [Branch; 6] {
        // A single temporal tile has no consumers for the padded suffix.
        // Keep the six-slot interface used by the router and capture hooks.
        macro_rules! prefix {
            ($n:literal) => {{
                let rows: &[R; $n] = res[..$n].try_into().unwrap();
                let mut active = if parallel {
                    self.mix_parallel(rows)
                } else {
                    self.mix(rows)
                }
                .into_iter();
                std::array::from_fn(|_| {
                    active.next().unwrap_or_else(|| Branch {
                        input: [0.; 2048],
                        inject: [0.; 4],
                    })
                })
            }};
        }
        match width {
            2 => prefix!(2),
            3 => prefix!(3),
            4 => prefix!(4),
            5 => prefix!(5),
            _ => unreachable!(),
        }
    }
    // Keep each stream's reduction order and quantization exactly as in mix().
    #[cfg(feature = "runtime")]
    fn mix6_parallel(
        &self,
        residual: &[impl std::borrow::Borrow<Residual> + Sync; 6],
    ) -> [Branch; 6] {
        self.mix_parallel(residual)
    }
    #[cfg(feature = "runtime")]
    fn mix_parallel<const N: usize>(
        &self,
        residual: &[impl std::borrow::Borrow<Residual> + Sync; N],
    ) -> [Branch; N] {
        const {
            assert!(N >= 1 && N <= 6);
        }
        use rayon::prelude::*;
        // Take ownership before entering Rayon so nested work can use its own buffer.
        // Both slices are fully overwritten by the stream loop below.
        let lanes = MIX_RMS_LANES.get();
        let reuse = N == 2 && REUSE_MIX.get();
        let cached = if reuse { MIX_BUFFERS.take() } else { None };
        let (mut normed, mut packed) = if let Some(buffers) = cached {
            MIX_HITS.set(MIX_HITS.get() + 1);
            buffers
        } else {
            let zero = qrox::q8::Block { scale: [0; 2], values: [0; 32] };
            (vec![0.; 8192 * N], vec![zero; 256 * N])
        };
        normed
            .par_chunks_mut(2048)
            .zip(packed.par_chunks_mut(64))
            .enumerate()
            .for_each(|(i, (dst, blocks))| {
                let stream = &residual[i / 4].borrow()[i % 4];
                let weights = &self.norm[i % 4 * 2048..][..2048];
                let inv = (mix_mean(stream, lanes) + 1e-6).sqrt().recip();
                for ((d, x), w) in dst.iter_mut().zip(stream).zip(weights) {
                    *d = x * inv * w;
                }
                for (b, row) in blocks.iter_mut().zip(dst.as_chunks::<32>().0) {
                    *b = quant(row);
                }
            });
        let mut low = vec![[0.; N]; self.down.rows];
        if N == 1 {
            let out = low.as_flattened_mut();
            #[cfg(all(
                feature = "runtime",
                target_arch = "x86_64",
                target_feature = "avx512vnni",
                target_feature = "avx512vl",
                target_feature = "f16c",
                target_feature = "fma"
            ))]
            if self.panels.enabled {
                let x: [_; 256] = std::array::from_fn(|i| qrox::q8::Single::pack(&packed[i]));
                out.par_chunks_mut(16).enumerate().for_each(|(i, dst)| {
                    if i < 16 {
                        self.panels.down[i].score(&x, dst.try_into().unwrap());
                    } else {
                        assert!(qrox::q8::matvec(self.injection_rows(), &packed, dst));
                    }
                });
                return self.finish(&normed, &low, true);
            }
            assert!(matvec(&self.down.blocks, &packed, out));
        } else if N < 6 {
            #[allow(unused_labels)]
            'project: {
                #[cfg(all(
                    target_arch = "x86_64",
                    target_feature = "avx512vnni",
                    target_feature = "avx512vl",
                    target_feature = "f16c",
                    target_feature = "fma"
                ))]
                if self.panels.enabled && Self::panel_prefix(N) {
                    // Pack live positions once. Each worker consumes all 16
                    // rows of a panel before advancing to the next K block.
                    let x: [[_; N]; 256] = std::array::from_fn(|k| {
                        std::array::from_fn(|i| qrox::q8::Single::pack(&packed[i * 256 + k]))
                    });
                    let out = &mut low;
                    out.par_chunks_mut(16).enumerate().for_each(|(i, dst)| {
                        if i < 16 {
                            self.panels.down[i].score_mix(&x, dst.try_into().unwrap());
                        } else {
                            assert!(qrox::q8::matvec_columns(self.injection_rows(), &packed, dst));
                        }
                    });
                    if N == 2 {
                        HC_PAIR_HITS.set(HC_PAIR_HITS.get() + 1);
                    } else {
                        let mut hits = HC_SHORT_HITS.get();
                        hits[N - 3] += 1;
                        HC_SHORT_HITS.set(hits);
                    }
                    break 'project;
                }
                assert!(crate::parallel::matvec_tail(&self.down.blocks, &packed, &mut low));
            }
        } else {
            #[cfg(all(
                feature = "runtime",
                target_arch = "x86_64",
                target_feature = "avx512vnni",
                target_feature = "avx512vl",
                target_feature = "f16c",
                target_feature = "fma"
            ))]
            if self.panels.six {
                let x: [[_; 6]; 256] = std::array::from_fn(|k| {
                    std::array::from_fn(|i| qrox::q8::Single::pack(&packed[i * 256 + k]))
                });
                let out = low.as_flattened_mut().as_chunks_mut::<6>().0;
                out.par_chunks_mut(16).enumerate().for_each(|(i, dst)| {
                    if i < 16 {
                        self.panels.down[i].score6_tile::<4, 16, 3>(&x, dst.try_into().unwrap());
                    } else {
                        // Four injection coefficients, outside the 16-row panels.
                        assert!(qrox::q8::matvec6(self.injection_rows(), &packed, dst));
                    }
                });
                return self.finish(&normed, &low, true);
            }
            assert!(matvec6(
                &self.down.blocks,
                &packed,
                low.as_flattened_mut().as_chunks_mut::<6>().0
            ));
        }
        let result = self.finish(&normed, &low, true);
        if reuse {
            MIX_BUFFERS.set(Some((normed, packed)));
        }
        result
    }
    #[cfg(feature = "runtime")]
    // A worker owns matching columns across all four streams. Consume the
    // logits while still hot, preserving the stream reduction order.
    fn gate_tiles<const N: usize>(
        normed: &[f32],
        kernel: impl Fn(usize, &mut [[f32; N]]) -> bool + Sync,
    ) -> Vec<[f32; N]> {
        use rayon::prelude::*;
        const TILE: usize = 64;
        let mut sum = vec![[0.; N]; 2048];
        sum.par_chunks_mut(TILE).enumerate().for_each(|(t, dst)| {
            let mut logits = [[0.; N]; TILE];
            for stream in 0..4 {
                let row = stream * 2048 + t * TILE;
                assert!(kernel(row, &mut logits));
                crate::silu::sigmoid(logits.as_flattened_mut());
                for j in 0..TILE {
                    for i in 0..N {
                        dst[j][i] += normed[i * 8192 + row + j] * logits[j][i];
                    }
                }
            }
        });
        sum
    }
    #[cfg(feature = "runtime")]
    fn gate_block<const N: usize>(low: &[[f32; N]], column: usize, block: usize) -> qrox::q8::Block {
        // The down projection is row-major. Gather one activation block
        // at a time so the gated path never materializes a transposed Vec.
        let rows = &low[32 * block..][..32];
        quant(&std::array::from_fn(|j| {
            let v = rows[j][column] * 0.25;
            v * sigmoid(v)
        }))
    }

    #[cfg(feature = "runtime")]
    fn gate_short<const N: usize>(&self, low: &[[f32; N]], normed: &[f32]) -> Vec<[f32; N]> {
        let x: [[_; 8]; N] =
            std::array::from_fn(|t| std::array::from_fn(|i| Self::gate_block(low, t, i)));
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512vnni",
            target_feature = "avx512vl",
            target_feature = "f16c",
            target_feature = "fma"
        ))]
        if N == 2 && DUAL_GATE.get() {
            // All 8192 rows use the same eight pairs. Keep the packed
            // activations and signed dot corrections local to this call.
            use qrox::q8::packed;
            let mut pairs = packed::dual(x.as_flattened());
            let packed: [_; 8] = std::array::from_fn(|_| pairs.next().unwrap());
            DUAL_GATE_CALLS.set(DUAL_GATE_CALLS.get() + 1);
            return Self::gate_tiles(normed, |row, dst| {
                let weights = &self.up.blocks[row * 8..(row + dst.len()) * 8];
                packed::apply_dual(weights, &packed, dst)
            });
        }
        Self::gate_tiles(normed, |row, dst| {
            let weights = &self.up.blocks[row * 8..(row + dst.len()) * 8];
            qrox::q8::matvec_columns(weights, x.as_flattened(), dst)
        })
    }
    #[cfg(feature = "runtime")]
    fn gate6(&self, x: &[qrox::q8::Block; 48], normed: &[f32]) -> Vec<[f32; 6]> {
        use qrox::q8;
        let compute = |kernel: &(dyn Fn(usize, &mut [[f32; 6]]) -> bool + Sync)| {
            Self::gate_tiles(normed, kernel)
        };
        #[cfg(all(
            feature = "runtime",
            target_arch = "x86_64",
            target_feature = "avx512vnni",
            target_feature = "avx512vl",
            target_feature = "f16c",
            target_feature = "fma"
        ))]
        if self.panels.six {
            let cols: [[_; 6]; 8] =
                std::array::from_fn(|k| std::array::from_fn(|i| q8::Single::pack(&x[i * 8 + k])));
            return compute(&|row, y| {
                for (j, dst) in y.as_chunks_mut::<16>().0.iter_mut().enumerate() {
                    self.panels.up[row / 16 + j].score6_tile::<4, 8, 3>(&cols, dst);
                }
                true
            });
        }
        const TILE: usize = 64;
        let weights = |row: usize| &self.up.blocks[row * 8..(row + TILE) * 8];
        #[cfg(any(
            all(target_arch = "aarch64", target_feature = "dotprod"),
            all(
                target_arch = "x86_64",
                target_feature = "avx512vnni",
                target_feature = "avx512vl",
                target_feature = "f16c",
                target_feature = "fma"
            )
        ))]
        if self.up.rows >= crate::parallel::PACK_MIN_ROWS.get() {
            if crate::parallel::EXPAND_Q8.get() {
                let p: Vec<_> = q8::packed::expand(x).collect();
                return compute(&|w, y| q8::packed::apply_expanded(weights(w), &p, y));
            }
            let p: Vec<_> = q8::packed::pack(x).collect();
            let kernel = crate::parallel::six_kernel(p.len());
            return compute(&|w, y| kernel(weights(w), &p, y));
        }
        compute(&|w, y| q8::matvec6(weights(w), x, y))
    }
    fn finish<const N: usize>(
        &self,
        normed: &[f32],
        low: &[[f32; N]],
        _parallel: bool,
    ) -> [Branch; N] {
        #[cfg(feature = "runtime")]
        if N == 1 && (self.both_widths() || (FUSE_GATE.get() && crate::parallel::active())) {
            use rayon::prelude::*;
            // Own the same output columns across all four streams. Keep only
            // one tile of logits per worker and preserve the stream order.
            let packed: [_; 8] = std::array::from_fn(|k| Self::gate_block(low, 0, k));
            let kernel = crate::parallel::single_kernel();
            let mut input = [0.; 2048];
            #[cfg(all(
                feature = "runtime",
                target_arch = "x86_64",
                target_feature = "avx512vnni",
                target_feature = "avx512vl",
                target_feature = "f16c",
                target_feature = "fma"
            ))]
            let singles = self
                .panels
                .enabled
                .then(|| std::array::from_fn::<_, 8, _>(|i| qrox::q8::Single::pack(&packed[i])));
            const TILE: usize = 128;
            let score = |row: usize, logits: &mut [f32; TILE]| {
                #[cfg(all(
                    feature = "runtime",
                    target_arch = "x86_64",
                    target_feature = "avx512vnni",
                    target_feature = "avx512vl",
                    target_feature = "f16c",
                    target_feature = "fma"
                ))]
                if let Some(x) = &singles {
                    for (j, dst) in logits.as_chunks_mut::<16>().0.iter_mut().enumerate() {
                        self.panels.up[row / 16 + j].score(x, dst);
                    }
                    return;
                }
                let w = &self.up.blocks[row * 8..(row + TILE) * 8];
                assert!(kernel(w, &packed, logits));
            };
            input.par_chunks_mut(TILE).enumerate().for_each(|(t, dst)| {
                let mut logits = [0.; TILE];
                for stream in 0..4 {
                    let row = stream * 2048 + t * TILE;
                    score(row, &mut logits);
                    crate::silu::sigmoid(&mut logits);
                    for j in 0..TILE {
                        dst[j] += normed[row + j] * logits[j];
                    }
                }
                for x in dst {
                    *x *= 0.25;
                }
            });
            return std::array::from_fn(|_| Branch {
                input,
                inject: if low.len() == 256 {
                    [0.; 4]
                } else {
                    std::array::from_fn(|k| 2. * sigmoid(low[256 + k][0] * 0.25))
                },
            });
        }
        #[cfg(all(
            feature = "runtime", target_arch = "x86_64",
            target_feature = "avx512vnni", target_feature = "avx512vl",
            target_feature = "f16c", target_feature = "fma"
        ))]
        if self.both_widths() && Self::panel_prefix(N) {
            // Both raw projections may already have been released.
            let x: [[_; N]; 8] = std::array::from_fn(|k| {
                std::array::from_fn(|i| qrox::q8::Single::pack(&Self::gate_block(low, i, k)))
            });
            let sum = Self::gate_tiles::<N>(normed, |row, dst| {
                for (j, tile) in dst.as_chunks_mut::<16>().0.iter_mut().enumerate() {
                    self.panels.up[row / 16 + j].score_mix(&x, tile);
                }
                true
            });
            return std::array::from_fn(|i| Branch {
                input: std::array::from_fn(|j| sum[j][i] * 0.25),
                inject: if low.len() == 256 {
                    [0.; 4]
                } else {
                    std::array::from_fn(|k| 2. * sigmoid(low[256 + k][i] * 0.25))
                },
            });
        }
        #[cfg(feature = "runtime")]
        if ((N == 2 && FUSE_GATE2.get()) || (matches!(N, 3 | 4) && FUSE_GATE34.get()))
            && crate::parallel::active()
        {
            if N == 2 {
                GATE2_CALLS.set(GATE2_CALLS.get() + 1);
            } else {
                GATE34_CALLS.set(GATE34_CALLS.get() + 1);
            }
            if N == 2 && DIRECT_GATE2.get() {
                use rayon::prelude::*;
                let x: [_; 16] = std::array::from_fn(|i| Self::gate_block(low, i / 8, i % 8));
                // Pack once before Rayon splits the output. All 128 tiles
                // share the same two inputs and signed VNNI corrections.
                #[cfg(all(
                    target_arch = "x86_64",
                    target_feature = "avx512vnni",
                    target_feature = "avx512vl",
                    target_feature = "f16c",
                    target_feature = "fma"
                ))]
                let dual = DUAL_GATE.get().then(|| {
                    DUAL_GATE_CALLS.set(DUAL_GATE_CALLS.get() + 1);
                    let mut pairs = qrox::q8::packed::dual(&x);
                    std::array::from_fn::<_, 8, _>(|_| pairs.next().unwrap())
                });
                let score = |weights: &[qrox::q8::Block], dst: &mut [[f32; 2]]| {
                    #[cfg(all(
                        target_arch = "x86_64",
                        target_feature = "avx512vnni",
                        target_feature = "avx512vl",
                        target_feature = "f16c",
                        target_feature = "fma"
                    ))]
                    if let Some(packed) = &dual {
                        return qrox::q8::packed::apply_dual(weights, packed, dst);
                    }
                    qrox::q8::matvec_columns(weights, &x, dst)
                };
                let mut branches: [Branch; N] = std::array::from_fn(|i| Branch {
                    input: [0.; 2048],
                    inject: if low.len() == 256 {
                        [0.; 4]
                    } else {
                        std::array::from_fn(|k| 2. * sigmoid(low[256 + k][i] * 0.25))
                    },
                });
                // Each worker owns the same output range for both positions.
                // Preserve the four stream additions before scaling either result.
                let (first, second) = branches.split_at_mut(1);
                const TILE: usize = 64;
                first[0].input.par_chunks_mut(TILE)
                    .zip(second[0].input.par_chunks_mut(TILE))
                    .enumerate()
                    .for_each(|(t, (a, b))| {
                        let mut logits = [[0.; 2]; TILE];
                        for stream in 0..4 {
                            let row = stream * 2048 + t * TILE;
                            let weights = &self.up.blocks[row * 8..(row + TILE) * 8];
                            assert!(score(weights, &mut logits));
                            crate::silu::sigmoid(logits.as_flattened_mut());
                            let left = &normed[row..row + TILE];
                            let right = &normed[8192 + row..8192 + row + TILE];
                            let a = &mut a[..TILE];
                            let b = &mut b[..TILE];
                            for j in 0..TILE {
                                a[j] += left[j] * logits[j][0];
                                b[j] += right[j] * logits[j][1];
                            }
                        }
                        for v in a.iter_mut().chain(b) {
                            *v *= 0.25;
                        }
                    });
                return branches;
            }
            let sum = self.gate_short::<N>(low, normed);
            return std::array::from_fn(|i| Branch {
                input: std::array::from_fn(|j| sum[j][i] * 0.25),
                inject: if low.len() == 256 {
                    [0.; 4]
                } else {
                    std::array::from_fn(|k| 2. * sigmoid(low[256 + k][i] * 0.25))
                },
            });
        }
        #[cfg(feature = "runtime")]
        if N == 6 && (self.both_widths() || (FUSE_GATE6.get() && crate::parallel::active())) {
            let x = std::array::from_fn(|i| Self::gate_block(low, i / 8, i % 8));
            let sum = self.gate6(&x, normed);
            return std::array::from_fn(|i| Branch {
                input: std::array::from_fn(|j| sum[j][i] * 0.25),
                inject: if low.len() == 256 {
                    [0.; 4]
                } else {
                    std::array::from_fn(|k| 2. * sigmoid(low[256 + k][i] * 0.25))
                },
            });
        }
        let mut hidden = Vec::with_capacity(N * 256);
        for i in 0..N {
            for row in &low[..256] {
                let v = row[i] * 0.25;
                hidden.push(v * sigmoid(v));
            }
        }
        let mut gate = multiply::<N>(&self.up, &hidden);
        crate::silu::sigmoid(gate.as_flattened_mut());
        let branch = |i: usize| {
            let mut input = [0.; 2048];
            for (k, row) in gate.iter().enumerate() {
                input[k % 2048] += normed[8192 * i + k] * row[i];
            }
            for v in &mut input {
                *v *= 0.25
            }
            Branch {
                input,
                inject: if low.len() == 256 {
                    [0.; 4]
                } else {
                    std::array::from_fn(|k| 2. * sigmoid(low[256 + k][i] * 0.25))
                },
            }
        };
        #[cfg(feature = "runtime")]
        if _parallel {
            use rayon::prelude::*;
            let mut out = std::array::from_fn(|_| Branch {
                input: [0.; 2048],
                inject: [0.; 4],
            });
            out.par_iter_mut()
                .enumerate()
                .for_each(|(i, b)| *b = branch(i));
            return out;
        }
        std::array::from_fn(branch)
    }
}
impl Branch {
    fn combine(&self, residual: &mut Residual, output: &[f32; 2048]) {
        for (stream, scale) in residual.iter_mut().zip(self.inject) {
            for (v, x) in stream.iter_mut().zip(output) {
                *v += scale * x
            }
        }
    }
}
pub trait Attention: Sized {
    type Cache: Default;
    fn load(idx: &Index, r: &mut (impl Read + Seek), layer: u32) -> io::Result<Self>;
    fn step(&self, cache: &mut Self::Cache, x: &[f32; 2048]) -> [f32; 2048];
    #[cfg(feature = "runtime")]
    fn step_slots(
        &self,
        caches: &mut [Self::Cache],
        slots: &[usize],
        x: &[[f32; 2048]; 6],
    ) -> [[f32; 2048]; 6] {
        std::array::from_fn(|i| {
            slots
                .get(i)
                .map_or([0.; 2048], |&slot| self.step(&mut caches[slot], &x[i]))
        })
    }
    #[cfg(feature = "runtime")]
    fn verify_prefix(
        &self,
        c: &mut [Self::Cache],
        x: &[[f32; 2048]; 6],
        _live: usize,
    ) -> [[f32; 2048]; 6] {
        self.step6(c, x)
    }
    /// One cache advances six positions. Six caches advance one position each.
    fn step6(&self, caches: &mut [Self::Cache], x: &[[f32; 2048]; 6]) -> [[f32; 2048]; 6];
}
impl Attention for gdn::Layer {
    type Cache = gdn::Cache;
    fn load(idx: &Index, r: &mut (impl Read + Seek), layer: u32) -> io::Result<Self> {
        if layer % 4 == 3 {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        Self::load(idx, r, layer)
    }
    fn step(&self, c: &mut Self::Cache, x: &[f32; 2048]) -> [f32; 2048] {
        self.step(c, x)
    }
    fn step6(&self, c: &mut [Self::Cache], x: &[[f32; 2048]; 6]) -> [[f32; 2048]; 6] {
        self.batch6(c, x)
    }
    #[cfg(feature = "runtime")]
    fn verify_prefix(
        &self,
        c: &mut [Self::Cache],
        x: &[[f32; 2048]; 6],
        live: usize,
    ) -> [[f32; 2048]; 6] {
        self.mapped6(c, x, None, live)
    }
    #[cfg(feature = "runtime")]
    fn step_slots(
        &self,
        caches: &mut [Self::Cache],
        slots: &[usize],
        x: &[[f32; 2048]; 6],
    ) -> [[f32; 2048]; 6] {
        self.mapped6(caches, x, Some(slots), 6)
    }
}
pub struct Linear<A: Attention> {
    attn_mix: Mix,
    pub(super) attn: A,
    ffn_mix: Mix,
    ffn: moe::Layer,
}
impl<A: Attention> Linear<A> {
    pub fn load(r: &mut (impl Read + Seek), idx: &Index, layer: u32) -> io::Result<Self> {
        if layer >= 40 {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        Ok(Self {
            attn_mix: Mix::load(r, idx, layer, "attn")?,
            attn: A::load(idx, r, layer)?,
            ffn_mix: Mix::load(r, idx, layer, "ffn")?,
            ffn: moe::Layer::load(r, idx, layer)?,
        })
    }
    pub fn step(&self, cache: &mut A::Cache, res: &mut Residual) {
        self.step_timed(cache, res, &mut Default::default(), &mut None);
    }
    fn step_timed(
        &self,
        cache: &mut A::Cache,
        res: &mut Residual,
        stages: &mut [std::time::Duration; 3],
        tap: &mut Tap<'_>,
    ) {
        let f = self.prepare_one(cache, res, stages, tap);
        let start = Instant::now();
        #[cfg(all(unix, feature = "runtime"))]
        let _sample = generate::FaultSample::begin();
        f.combine(res, &self.ffn.step(&f.input));
        stages[2] += start.elapsed();
    }
    fn prepare_one(
        &self,
        cache: &mut A::Cache,
        res: &mut Residual,
        stages: &mut [std::time::Duration; 3],
        tap: &mut Tap<'_>,
    ) -> Branch {
        let start = Instant::now();
        let [a] = self.attn_mix.mix(std::array::from_ref(res));
        if let Some(f) = tap {
            f(std::slice::from_ref(&a));
        }
        let after_mix = Instant::now();
        a.combine(res, &self.attn.step(cache, &a.input));
        let after_attn = Instant::now();
        let [f] = self.ffn_mix.mix(std::array::from_ref(res));
        let after_mix2 = Instant::now();
        stages[0] += after_mix - start + (after_mix2 - after_attn);
        stages[1] += after_attn - after_mix;
        f
    }
    pub fn step6(&self, caches: &mut [A::Cache; 6], res: &mut [Residual; 6]) {
        self.step6_timed(
            caches,
            res,
            &mut Default::default(),
            Schedule::Independent,
            &mut None,
        );
    }
    fn step6_timed<R: std::borrow::BorrowMut<Residual> + Sync + Send>(
        &self,
        caches: &mut [A::Cache],
        res: &mut [R; 6],
        stages: &mut [std::time::Duration; 3],
        schedule: Schedule,
        tap: &mut Tap<'_>,
    ) {
        #[cfg(feature = "runtime")]
        if let Schedule::Tail {
            projection_width: 2,
            parallel_mix,
            finished: [false, false, true, true, true, true],
        } = schedule {
            if COMPACT_PAIR.get() && caches.len() == 1 && tap.is_none()
                && TRIM_RESIDUAL.get() && LIVE_MIX.get() && crate::parallel::active()
                && self.attn_mix.can_mix_prefix(2) && self.ffn_mix.can_mix_prefix(2)
            {
                self.step_pair(caches, (&mut res[..2]).try_into().unwrap(), stages, parallel_mix);
                return;
            }
        }
        let f = self.prepare6(caches, res, stages, schedule, tap);
        let start = Instant::now();
        #[cfg(all(unix, feature = "runtime"))]
        let _sample = generate::FaultSample::begin();
        self.apply_ffn6(res, &f, schedule);
        stages[2] += start.elapsed();
    }
    // Preserve the six-position attention journal. Mix and FFN need only
    // the two live branches. Unused router slots retain zero input.
    #[cfg(feature = "runtime")]
    fn step_pair<R: std::borrow::BorrowMut<Residual> + Sync>(
        &self,
        caches: &mut [A::Cache],
        res: &mut [R; 2],
        stages: &mut [std::time::Duration; 3],
        parallel: bool,
    ) {
        let mix = |m: &Mix, rows: &[R; 2]| {
            if parallel { m.mix_parallel(rows) } else { m.mix(rows) }
        };
        let start = Instant::now();
        let a = mix(&self.attn_mix, res);
        let mixed = Instant::now();
        let zero = [0.; 2048];
        let inputs = [a[0].input, a[1].input, zero, zero, zero, zero];
        let y = self.attn.verify_prefix(caches, &inputs, 2);
        for i in 0..2 {
            a[i].combine(res[i].borrow_mut(), &y[i]);
        }
        let attended = Instant::now();
        let f = mix(&self.ffn_mix, res);
        let routed = Instant::now();
        stages[0] += (mixed - start) + (routed - attended);
        stages[1] += attended - mixed;
        #[cfg(unix)]
        let _sample = generate::FaultSample::begin();
        let x = [&f[0].input, &f[1].input, &zero, &zero, &zero, &zero];
        let out = self.ffn.grouped_live(x, &[0, 1]);
        for i in 0..2 {
            f[i].combine(res[i].borrow_mut(), &out[i]);
        }
        stages[2] += routed.elapsed();
        PAIR_BLOCKS.set(PAIR_BLOCKS.get() + 1);
        SKIPPED_RESIDUALS.set(SKIPPED_RESIDUALS.get() + 4);
    }
    fn prepare6<R: std::borrow::BorrowMut<Residual> + Sync>(
        &self,
        caches: &mut [A::Cache],
        res: &mut [R; 6],
        stages: &mut [std::time::Duration; 3],
        _schedule: Schedule,
        tap: &mut Tap<'_>,
    ) -> [Branch; 6] {
        let mix = |m: &Mix, res: &[R; 6]| {
            #[cfg(feature = "runtime")]
            if let Schedule::Tail {
                projection_width,
                parallel_mix,
                finished,
            } = _schedule
            {
                if LIVE_MIX.get()
                    && m.can_mix_prefix(projection_width)
                    && finished == std::array::from_fn(|i| i >= projection_width)
                {
                    return m.mix_prefix(
                        res,
                        projection_width,
                        parallel_mix && crate::parallel::active(),
                    );
                }
            }
            #[cfg(feature = "runtime")]
            if matches!(
                _schedule,
                Schedule::Grouped { parallel_mix: true }
                    | Schedule::Tail {
                        parallel_mix: true,
                        ..
                    }
            ) && crate::parallel::active()
            {
                return m.mix6_parallel(res);
            }
            m.mix(res)
        };
        let start = Instant::now();
        let a = mix(&self.attn_mix, res);
        if let Some(f) = tap {
            f(&a);
        }
        let after_mix = Instant::now();
        let inputs = std::array::from_fn(|i| a[i].input);
        #[cfg(feature = "runtime")]
        let y = match _schedule {
            Schedule::Tail {
                projection_width: live,
                ..
            } if (2..6).contains(&live) && caches.len() == 1 => {
                self.attn.verify_prefix(caches, &inputs, live)
            }
            _ => self.attn.step6(caches, &inputs),
        };
        #[cfg(not(feature = "runtime"))]
        let y = self.attn.step6(caches, &inputs);
        // A short temporal draft has no consumer for residuals after
        // projection_width. Independent request tails still use all slots.
        #[cfg(feature = "runtime")]
        let rows = match _schedule {
            Schedule::Tail {
                projection_width: width @ 2..=5,
                ..
            } if caches.len() == 1 && TRIM_RESIDUAL.get() => {
                SKIPPED_RESIDUALS.set(SKIPPED_RESIDUALS.get() + 6 - width);
                width
            }
            _ => 6,
        };
        #[cfg(not(feature = "runtime"))]
        let rows = 6;
        for i in 0..rows {
            a[i].combine(res[i].borrow_mut(), &y[i]);
        }
        let after_attn = Instant::now();
        let f = mix(&self.ffn_mix, res);
        let after_mix2 = Instant::now();

        stages[0] += after_mix - start + (after_mix2 - after_attn);
        stages[1] += after_attn - after_mix;
        f
    }
    fn apply_ffn6<R: std::borrow::BorrowMut<Residual> + Send>(
        &self,
        res: &mut [R; 6],
        f: &[Branch; 6],
        _schedule: Schedule,
    ) {
        #[cfg(feature = "runtime")]
        if crate::parallel::active() {
            if let Schedule::Tail { finished, .. } = _schedule {
                let mut lanes = [0; 6];
                let mut count = 0;
                for (i, done) in finished.iter().enumerate() {
                    if !done {
                        lanes[count] = i;
                        count += 1;
                    }
                }
                let live = &lanes[..count];
                let y = self.ffn.grouped_live(f.each_ref().map(|b| &b.input), live);
                for (&i, row) in live.iter().zip(y) {
                    f[i].combine(res[i].borrow_mut(), &row);
                }
                return;
            }
            if matches!(_schedule, Schedule::Grouped { .. }) {
                let y = self.ffn.grouped(f.each_ref().map(|b| &b.input));
                for i in 0..6 {
                    f[i].combine(res[i].borrow_mut(), &y[i]);
                }
                return;
            }
            if matches!(_schedule, Schedule::Independent) {
                use rayon::prelude::*;
                let ffn = &self.ffn;
                res.par_iter_mut().zip(f.par_iter()).for_each(|(dst, b)| {
                    b.combine(dst.borrow_mut(), &ffn.step_independent(&b.input))
                });
                return;
            }
            let y = self.ffn.step6(f.each_ref().map(|b| &b.input));
            for i in 0..6 {
                f[i].combine(res[i].borrow_mut(), &y[i]);
            }
            return;
        }
        for i in 0..6 {
            f[i].combine(res[i].borrow_mut(), &self.ffn.step(&f[i].input));
        }
    }
}
pub fn profile<A: Attention>(
    r: &mut (impl Read + Seek),
    idx: &Index,
    layer: u32,
) -> io::Result<()> {
    profile_inputs::<A>(r, idx, layer, &mut samples())
}

fn samples() -> Vec<Vec<Residual>> {
    (0..19)
        .map(|t| {
            let mut x = vec![[[0.; 2048]; 4]; 6];
            for (k, row) in x.as_flattened_mut().iter_mut().enumerate() {
                *row = gdn::sample(24 * t + k);
            }
            x
        })
        .collect()
}

// Feed all positions through each layer in turn, keeping a single layer resident.
// This measures the core block stack only. PLE is bypassed.
pub fn stack(r: &mut (impl Read + Seek), idx: &Index) -> io::Result<()> {
    let mut xs = samples();
    for layer in 0..40 {
        if layer % 4 == 3 {
            profile_inputs::<super::qsa::Layer>(r, idx, layer, &mut xs)?
        } else {
            profile_inputs::<gdn::Layer>(r, idx, layer, &mut xs)?
        }
    }
    Ok(())
}

fn profile_inputs<A: Attention>(
    r: &mut (impl Read + Seek),
    idx: &Index,
    layer: u32,
    xs: &mut [Vec<Residual>],
) -> io::Result<()> {
    let start = Instant::now();
    let model = Linear::<A>::load(r, idx, layer)?;
    let load = start.elapsed();
    let mut seq: [A::Cache; 6] = Default::default();
    let mut batch: [A::Cache; 6] = Default::default();
    let mut times: [Vec<_>; 2] = Default::default();
    let mut last = 0.;
    for (t, x) in xs.iter_mut().enumerate() {
        let mut y = x.clone();
        for i in [t % 2, 1 - t % 2] {
            let start = Instant::now();
            if i == 0 {
                for (cache, res) in seq.iter_mut().zip(x.iter_mut()) {
                    model.step(cache, res)
                }
            } else {
                model.step6(&mut batch, y.as_mut_slice().try_into().unwrap())
            }
            if t >= 2 {
                times[i].push(start.elapsed())
            }
        }
        assert!(*x == y, "residual mismatch layer={layer} step={t}");
        last = x
            .as_flattened()
            .as_flattened()
            .iter()
            .map(|v| v * v)
            .sum::<f32>()
            .sqrt();
        assert!(last.is_finite());
    }
    let [serial, shared] = times.map(|mut v| {
        v.sort();
        v[v.len() / 2].as_secs_f64() * 1e6
    });
    println!("layer={layer} load_ms={:.2} separate_us={serial:.2} shared_us={shared:.2} speedup={:.3} last_norm={last:.6}",load.as_secs_f64()*1e3,serial/shared);
    Ok(())
}

#[test]
fn zero_logits_average_normalized_streams_and_inject_once() {
    let matrix = |width, rows| Matrix {
        width,
        rows,
        blocks: crate::gguf::Blocks::Owned(vec![
            qrox::q8::Block {
                scale: [0; 2],
                values: [0; 32]
            };
            width * rows / 32
        ]),
    };
    let mix = Mix::new(vec![1.; 8192], matrix(8192, 260), matrix(256, 8192));
    let mut x: [Residual; 6] =
        std::array::from_fn(|i| std::array::from_fn(|j| [if j < i { -2. } else { 2. }; 2048]));
    let batch = mix.mix(&x);
    for (i, (streams, b)) in x.iter_mut().zip(batch).enumerate() {
        assert_eq!(mix.mix(std::array::from_ref(streams))[0].input, b.input);
        let expected = 0.5 - 0.25 * i.min(4) as f32;
        assert!(b.input.iter().all(|v| (v - expected).abs() < 1e-6));
        b.combine(streams, &[1.; 2048]);
        for (j, s) in streams.iter().enumerate() {
            assert_eq!(*s, [if j < i { -1. } else { 3. }; 2048]);
        }
    }
}

#[cfg(all(test, feature = "runtime"))]
#[test]
fn fused_gate_preserves_four_streams() {
    let mut up = Matrix {
        width: 256,
        rows: 8192,
        blocks: Default::default(),
    };
    for k in 0..8192 * 8 {
        up.blocks.make_mut().push(quant(&std::array::from_fn(|j| {
            ((k * 17 + j * 31) % 113) as f32 / 113. - 0.5
        })));
    }
    let mix = Mix::new(
        vec![],
        Matrix {
            width: 8192,
            rows: 260,
            blocks: Default::default(),
        },
        up,
    );
    let normed = (0..8192).map(|i| (i % 19) as f32 - 8.).collect::<Vec<_>>();
    let low = (0..260)
        .map(|i| [(i % 29) as f32 - 13.])
        .collect::<Vec<_>>();
    rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .stack_size(8 << 20)
        .build()
        .unwrap()
        .install(|| {
            for len in [256, 260] {
                let six = std::array::from_fn::<_, 6, _>(|i| gdn::sample(i));
                let inputs = six
                    .iter()
                    .flat_map(|x| x.iter().cycle().take(8192).copied())
                    .collect::<Vec<_>>();
                let small = low[..len]
                    .iter()
                    .map(|r| std::array::from_fn::<_, 6, _>(|i| r[0] + i as f32))
                    .collect::<Vec<_>>();
                FUSE_GATE6.set(false);
                let expected = mix.finish(&inputs, &small, true);
                FUSE_GATE6.set(true);
                let fused = mix.finish(&inputs, &small, true);
                for (a, b) in expected.iter().zip(&fused) {
                    assert_eq!(a.input.map(f32::to_bits), b.input.map(f32::to_bits));
                    assert_eq!(a.inject, b.inject);
                }
                FUSE_GATE.set(false);
                let [reference] = mix.finish(&normed, &low[..len], false);
                FUSE_GATE.set(true);
                let [actual] = mix.finish(&normed, &low[..len], false);
                assert_eq!(
                    reference.input.map(f32::to_bits),
                    actual.input.map(f32::to_bits)
                );
                assert_eq!(reference.inject, actual.inject);
            }
        });
}

#[cfg(all(test, feature = "runtime"))]
#[test]
#[ignore = "requires QROX_FIRST_SHARD and release build for timings"]
fn profile_hc_gate() {
    let file = std::fs::File::open(std::env::var_os("QROX_FIRST_SHARD").unwrap()).unwrap();
    let mut reader = std::io::BufReader::new(file);
    let index = Index::scan(&mut reader).unwrap();
    let mix = Mix::load(&mut reader, &index, 0, "attn").unwrap();
    let x: [Residual; 1] = [std::array::from_fn(|s| {
        std::array::from_fn(|i| ((s * 19 + i * 53) % 137) as f32 - 68.)
    })];
    for threads in [2, 4, 8] {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let [reference] = mix.mix(&x);
                let mut times = [vec![], vec![]];
                for i in 0..408 {
                    let fused = matches!(i % 4, 1 | 2);
                    FUSE_GATE.set(fused);
                    let start = Instant::now();
                    let [out] = mix.mix(std::hint::black_box(&x));
                    let elapsed = start.elapsed();
                    assert_eq!(
                        out.input.map(f32::to_bits),
                        reference.input.map(f32::to_bits)
                    );
                    assert_eq!(out.inject, reference.inject);
                    if i >= 8 {
                        times[fused as usize].push(elapsed.as_secs_f64() * 1e6);
                    }
                }
                let [base, fused] = times.map(|mut t| {
                    t.sort_unstable_by(f64::total_cmp);
                    (t[99] + t[100]) * 0.5
                });
                println!(
                    "threads={threads} base_us={base:.2} fused_us={fused:.2} speedup={:.3}",
                    base / fused
                );
            });
    }
}

pub fn forward(
    r: &mut (impl Read + Seek),
    table: &mut (impl Read + Seek),
    ids: &str,
) -> io::Result<()> {
    use super::{gguf::Ngrams, ple};
    let invalid = || io::Error::from(io::ErrorKind::InvalidInput);
    let ids: Vec<Vec<u64>> = ids
        .lines()
        .map(|l| {
            l.split_whitespace()
                .map(|s| s.parse().map_err(|_| invalid()))
                .collect()
        })
        .collect::<io::Result<_>>()?;
    if ids.len() != 6
        || !(3..=128).contains(&ids[0].len())
        || ids
            .iter()
            .any(|x| x.len() != ids[0].len() || x.iter().any(|&i| i >= 248320))
    {
        return Err(invalid());
    }
    let idx = Index::scan(r)?;
    let cfg = Ngrams::load(r)?;
    let tab = Index::scan(table)?;
    let mut xs = Vec::new();
    let start = Instant::now();
    for t in 0..ids[0].len() {
        let mut x = Vec::new();
        for seq in &ids {
            x.push([idx.token(r, seq[t])?; 4]);
        }
        xs.push(x);
    }
    println!("embedding_ms={:.3}", start.elapsed().as_secs_f64() * 1e3);
    for layer in 0..40 {
        if layer == 1 {
            let m = ple::Layer::load(&idx, r)?;
            let mut states: [ple::State; 6] = Default::default();
            let mut shared: [ple::State; 6] = Default::default();
            let mut times = [std::time::Duration::ZERO; 2];
            let mut lookup = std::time::Duration::ZERO;
            for (t, x) in xs.iter_mut().enumerate() {
                let timer = Instant::now();
                let mut e = [[0.; 2048]; 6];
                for i in 0..6 {
                    e[i] = ple::gather(&cfg, &tab, table, &ids[i][..=t])?;
                }
                lookup += timer.elapsed();
                let mut y = x.clone();
                for k in [t % 2, 1 - t % 2] {
                    let timer = Instant::now();
                    if k == 0 {
                        for i in 0..6 {
                            m.step(&mut states[i], &mut x[i], &e[i]);
                        }
                    } else {
                        m.step6(&mut shared, &mut y, &e);
                    }
                    times[k] += timer.elapsed();
                }
                assert!(*x == y, "PLE mismatch step={t}");
            }
            println!(
                "ple_serial_ms={:.3} ple_shared_ms={:.3} lookup_ms={:.3}",
                times[0].as_secs_f64() * 1e3,
                times[1].as_secs_f64() * 1e3,
                lookup.as_secs_f64() * 1e3
            );
        }
        if layer % 4 == 3 {
            profile_inputs::<super::qsa::Layer>(r, &idx, layer, &mut xs)?
        } else {
            profile_inputs::<gdn::Layer>(r, &idx, layer, &mut xs)?
        }
    }
    let (head, out) = load_head(&idx, r)?;
    let x: &[Residual; 6] = xs.last().unwrap().as_slice().try_into().unwrap();
    let start = Instant::now();
    let batch = head.mix(x);
    let flat: Vec<_> = batch.iter().flat_map(|b| b.input).collect();
    let logits = multiply::<6>(&out, &flat);
    let shared = start.elapsed();
    let start = Instant::now();
    let mut separate = std::time::Duration::ZERO;
    for i in 0..6 {
        let timer = Instant::now();
        let single = head.mix(std::array::from_ref(&x[i]));
        let y = multiply::<1>(&out, &single[0].input);
        separate += timer.elapsed();
        assert!(y
            .iter()
            .zip(&logits)
            .all(|(a, b)| a[0].is_finite() && a[0] == b[i]));
        let (id, [best]) = y
            .iter()
            .copied()
            .enumerate()
            .max_by(|a, b| a.1[0].total_cmp(&b.1[0]))
            .unwrap();
        let logprob = -y
            .iter()
            .map(|[v]| (v - best).exp() as f64)
            .sum::<f64>()
            .ln();
        println!("seq={i} next={id} logit={best:.5} logprob={logprob:.5}");
    }
    println!(
        "head_serial_ms={:.3} head_shared_ms={:.3} verify_inclusive_ms={:.3}",
        separate.as_secs_f64() * 1e3,
        shared.as_secs_f64() * 1e3,
        start.elapsed().as_secs_f64() * 1e3
    );
    Ok(())
}

fn load_head(idx: &Index, r: &mut (impl Read + Seek)) -> io::Result<(Mix, Matrix)> {
    let invalid = || io::Error::from(io::ErrorKind::InvalidData);
    let head = Mix::load_output(idx, r, "output_hc")?;
    let out = idx.q8(r, "output.weight")?;
    if (out.width, out.rows) != (2048, 248320) {
        return Err(invalid());
    }
    Ok((head, out))
}

#[cfg(feature = "runtime")]
#[path = "generate.rs"]
pub mod generate;

#[cfg(all(test, feature = "runtime"))]
#[test]
#[ignore = "release timings, optional QROX_FIRST_SHARD"]
fn profile_hc6() {
    let (mix, real) = hc_fixture();
    #[cfg(all(
        feature = "runtime",
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512vl",
        target_feature = "f16c",
        target_feature = "fma"
    ))]
    let mut mix = mix;
    for packed in [false, true] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .stack_size(8 << 20)
            .build()
            .unwrap();
        pool.broadcast(|_| {
            crate::parallel::PACK_MIN_ROWS.set(if packed { 0 } else { usize::MAX });
            #[cfg(all(
                target_arch = "x86_64",
                target_feature = "avx512vnni",
                target_feature = "avx512vl",
                target_feature = "f16c",
                target_feature = "fma"
            ))]
            crate::parallel::vnni::ZMM.set(true);
        });
        pool.install(|| {
            let modes = if cfg!(all(
                target_arch = "x86_64",
                target_feature = "avx512vnni",
                target_feature = "avx512vl",
                target_feature = "f16c",
                target_feature = "fma"
            )) {
                3
            } else {
                2
            };
            let mut times = vec![vec![]; modes];
            for t in 0..108 {
                let x = std::array::from_fn(|i| {
                    std::array::from_fn(|s| gdn::sample(t * 24 + i * 4 + s))
                });
                let mut reference: Option<[Branch; 6]> = None;
                for j in 0..modes {
                    let mode = (t + j) % modes;
                    FUSE_GATE6.set(mode != 0);
                    #[cfg(all(
                        feature = "runtime",
                        target_arch = "x86_64",
                        target_feature = "avx512vnni",
                        target_feature = "avx512vl",
                        target_feature = "f16c",
                        target_feature = "fma"
                    ))]
                    mix.pack16(false, mode == 2);
                    let start = Instant::now();
                    let result = mix.mix6_parallel(&x);
                    if t >= 8 {
                        times[mode].push(start.elapsed().as_nanos());
                    }
                    if let Some(rows) = &reference {
                        for (a, b) in rows.iter().zip(&result) {
                            assert!(a.input.iter().chain(&a.inject).all(|v| v.is_finite()));
                            assert_eq!(a.input.map(f32::to_bits), b.input.map(f32::to_bits));
                            assert_eq!(a.inject.map(f32::to_bits), b.inject.map(f32::to_bits));
                        }
                    } else {
                        reference = Some(result);
                    }
                }
            }
            let med: Vec<_> = times
                .into_iter()
                .map(|mut v| {
                    v.sort_unstable();
                    (v[49] + v[50]) / 2
                })
                .collect();
            eprintln!("hc6 real={real} packed={packed} base_fused_panel_ns={med:?}");
        });
    }
}

#[cfg(all(test, feature = "runtime"))]
#[test]
#[ignore = "requires QROX_FIRST_SHARD for complete GDN and QSA layers"]
fn profile_fused_layers() {
    fn run<A: Attention>(mut m: Linear<A>, layer: u32, set: impl Fn(&mut A, bool)) {
        for n in [1, 6] {
            let mut cache: [Vec<A::Cache>; 2] =
                std::array::from_fn(|_| (0..n).map(|_| A::Cache::default()).collect());
            let mut total = [vec![], vec![]];
            let mut stages = [[std::time::Duration::ZERO; 3]; 2];
            for (t, x) in samples().into_iter().chain(samples()).enumerate() {
                let mut results = [x.clone(), x];
                for i in [t % 2, 1 - t % 2] {
                    FUSE_GATE6.set(i == 1);
                    set(&mut m.attn, i == 1);
                    let mut times = Default::default();
                    let start = Instant::now();
                    m.step6_timed::<Residual>(
                        &mut cache[i],
                        results[i].as_mut_slice().try_into().unwrap(),
                        &mut times,
                        Schedule::Grouped { parallel_mix: true },
                        &mut None,
                    );
                    let elapsed = start.elapsed();
                    if t >= 4 {
                        total[i].push(elapsed.as_micros());
                        for (acc, v) in stages[i].iter_mut().zip(times) {
                            *acc += v;
                        }
                    }
                }
                assert!(results[0]
                    .as_flattened()
                    .as_flattened()
                    .iter()
                    .zip(results[1].as_flattened().as_flattened())
                    .all(|(a, b)| a.to_bits() == b.to_bits()));
            }
            let median = total.map(|mut v| {
                v.sort_unstable();
                (v[16] + v[17]) / 2
            });
            let avg = stages.map(|s| s.map(|d| d.as_micros() / 34));
            eprintln!(
                "hc6 layer={layer} sequences={n} median_us={median:?} avg_mix_attn_ffn_us={avg:?}"
            );
        }
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .stack_size(8 << 20)
        .build()
        .unwrap()
        .install(|| {
            let mut r = std::io::BufReader::new(
                std::fs::File::open(std::env::var_os("QROX_FIRST_SHARD").unwrap()).unwrap(),
            );
            let idx = Index::scan(&mut r).unwrap();
            run(
                Linear::<gdn::Layer>::load(&mut r, &idx, 0).unwrap(),
                0,
                |_, _| {},
            );
            run(
                Linear::<super::qsa::Layer>::load(&mut r, &idx, 3).unwrap(),
                3,
                |a, fused| a.set_fused_qkv(fused),
            );
        });
}

#[cfg(all(test, feature = "runtime"))]
fn hc_fixture() -> (Mix, bool) {
    let path = std::env::var_os("QROX_FIRST_SHARD");
    let real = path.is_some();
    let mix = if let Some(path) = path {
        let mut r = std::io::BufReader::new(std::fs::File::open(path).unwrap());
        let idx = Index::scan(&mut r).unwrap();
        Mix::load(&mut r, &idx, 0, "attn").unwrap()
    } else {
        let mut seed = 33u32;
        let mut matrix = |width, rows| Matrix {
            width,
            rows,
            blocks: (0..width * rows / 32)
                .map(|_| qrox::q8::Block {
                    scale: 0x0c00u16.to_le_bytes(),
                    values: std::array::from_fn(|_| {
                        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                        (seed >> 24) as i8
                    }),
                })
                .collect(),
        };
        Mix::new(vec![1.; 8192], matrix(8192, 260), matrix(256, 8192))
    };
    (mix, real)
}

#[cfg(all(test, feature = "runtime"))]
#[test]
#[ignore = "compare full single-token residual mixing, optional QROX_FIRST_SHARD"]
fn profile_hc16() {
    let (mut mix, real) = hc_fixture();
    let vnni = cfg!(all(
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512vl",
        target_feature = "f16c",
        target_feature = "fma"
    ));
    let count = if vnni { 4 } else { 3 };
    for threads in [2, 4, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .stack_size(8 << 20)
            .build()
            .unwrap();
        pool.broadcast(|_| crate::shared::SIMD_QUANT.set(true));
        pool.install(|| {
            #[cfg(all(
                feature = "runtime",
                target_arch = "x86_64",
                target_feature = "avx512vnni",
                target_feature = "avx512vl",
                target_feature = "f16c",
                target_feature = "fma"
            ))]
            {
                let now = Instant::now();
                let bytes = mix.pack16(true, false);
                if bytes != 0 {
                    println!("hc16_bytes={bytes} pack_us={}", now.elapsed().as_micros());
                }
            }
            let mut times = vec![Vec::new(); count];
            for t in 0..168 {
                let x = [std::array::from_fn(|s| gdn::sample(t * 4 + s))];
                let mut reference = None;
                for j in 0..count {
                    let mode = (j + t) % count;
                    MIX_STREAMS.set(mode >= 2);
                    FUSE_GATE.set(mode != 0);
                    #[cfg(all(
                        feature = "runtime",
                        target_arch = "x86_64",
                        target_feature = "avx512vnni",
                        target_feature = "avx512vl",
                        target_feature = "f16c",
                        target_feature = "fma"
                    ))]

                    assert_eq!(mix.pack16(mode == 3, false), 0);
                    let start = Instant::now();
                    let [out] = mix.mix(std::hint::black_box(&x));
                    let elapsed = start.elapsed().as_nanos();
                    if t >= 8 {
                        times[mode].push(elapsed);
                    }
                    let bits = (out.input.map(f32::to_bits), out.inject.map(f32::to_bits));
                    assert!(out.input.iter().chain(&out.inject).all(|v| v.is_finite()));
                    assert!(*reference.get_or_insert(bits) == bits, "mode={mode} t={t}");
                }
            }
            let med: Vec<_> = times
                .iter_mut()
                .map(|v| {
                    v.sort_unstable();
                    (v[79] + v[80]) / 2
                })
                .collect();
            println!("hc16_real={real} threads={threads} base_gate_streams_panel_ns={med:?}");
        });
    }
    mix.down.rows = 256;
    mix.down.blocks.make_mut().truncate(256 * 256);
    check_mix_streams(&mut mix);
}

#[cfg(all(test, feature = "runtime"))]
fn check_mix_streams(mix: &mut Mix) {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .stack_size(8 << 20)
        .build()
        .unwrap();
    pool.install(|| {
        let x = [std::array::from_fn(gdn::sample)];
        MIX_STREAMS.set(false);
        FUSE_GATE.set(false);
        let [reference] = mix.mix(&x);
        MIX_STREAMS.set(true);
        FUSE_GATE.set(true);
        #[cfg(all(
            feature = "runtime",
            target_arch = "x86_64",
            target_feature = "avx512vnni",
            target_feature = "avx512vl",
            target_feature = "f16c",
            target_feature = "fma"
        ))]
        mix.pack16(true, false);
        let [out] = mix.mix(&x);
        assert!(out.input.map(f32::to_bits) == reference.input.map(f32::to_bits));
        assert_eq!(
            out.inject.map(f32::to_bits),
            reference.inject.map(f32::to_bits)
        );
    });
}

#[cfg(all(test, feature = "runtime"))]
#[test]
fn mix_prefix_matches_full_tile() {
    let (mix, _) = hc_fixture();
    check_prefix_mix(&mix);
}

#[cfg(all(test, feature = "runtime"))]
#[test]
fn output_mix_prefix_matches_full_tile() {
    let (mut mix, _) = hc_fixture();
    mix.down.rows = 256;
    mix.down.blocks.make_mut().truncate(256 * 256);
    check_prefix_mix(&mix);
}

#[cfg(all(test, feature = "runtime"))]
fn check_prefix_mix(mix: &Mix) {
    rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .stack_size(8 << 20)
        .build()
        .unwrap()
        .install(|| {
            let x = std::array::from_fn(|i| std::array::from_fn(|j| gdn::sample(i * 4 + j)));
            for parallel in [false, true] {
                let full = if parallel {
                    mix.mix6_parallel(&x)
                } else {
                    mix.mix(&x)
                };
                for (n, fused, direct, dual) in [
                    (2, false, false, false), (2, true, false, true),
                    (2, true, true, false), (2, true, true, true),
                    (3, false, false, false), (3, true, false, false),
                    (4, false, false, false), (4, true, false, false), (5, false, false, false),
                ] {
                    REUSE_MIX.set(true);
                    MIX_RMS_LANES.set(fused);
                    MIX_HITS.set(0);
                    if parallel && n == 2 {
                        let mut other = x;
                        other.swap(0, 1);
                        mix.mix_prefix(&other, n, true);
                    }
                    DIRECT_GATE2.set(direct);
                    DUAL_GATE.set(dual);
                    FUSE_GATE2.set(fused);
                    FUSE_GATE34.set(fused);
                    GATE34_CALLS.set(0);
                    let actual = mix.mix_prefix(&x, n, parallel);
                    assert_eq!(MIX_HITS.get() > 0, parallel && n == 2);
                    assert_eq!(GATE34_CALLS.get(), usize::from(fused && n > 2));
                    for (a, b) in actual[..n].iter().zip(&full) {
                        assert_eq!(a.inject.map(f32::to_bits), b.inject.map(f32::to_bits));
                        assert!(a
                            .input
                            .iter()
                            .zip(&b.input)
                            .all(|(x, y)| x.is_finite() && x.to_bits() == y.to_bits()));
                    }
                }
            }
        });
}

#[cfg(all(test, feature = "runtime"))]
#[test]
fn mix_streams_preserve_injection() {
    let (mut mix, _) = hc_fixture();
    check_mix_streams(&mut mix);
}

#[cfg(all(
    test,
    feature = "runtime",
    target_arch = "x86_64",
    target_feature = "avx512vnni",
    target_feature = "avx512vl",
    target_feature = "f16c",
    target_feature = "fma"
))]
#[test]
#[ignore = "stream all 81 synthetic mixes with separate weight allocations"]
fn profile_hc16_stream() {
    assert!(
        std::env::var_os("QROX_FIRST_SHARD").is_none(),
        "synthetic benchmark only"
    );
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .stack_size(8 << 20)
        .build()
        .unwrap();
    pool.broadcast(|_| crate::shared::SIMD_QUANT.set(true));
    pool.install(|| {
        let mut mixes: Vec<_> = (0..81).map(|_| hc_fixture().0).collect();
        mixes[80].down.rows = 256;
        mixes[80].down.blocks.make_mut().truncate(256 * 256);
        let start = Instant::now();
        let bytes: usize = mixes.iter_mut().map(|m| m.pack16(true, false)).sum();
        let pack_ms = start.elapsed().as_millis();
        assert_eq!(bytes, 81 * 4456448);
        let mut times = [Vec::new(), Vec::new(), Vec::new()];
        for t in 0..21 {
            let inputs: Vec<[Residual; 1]> = (0..81)
                .map(|j| [std::array::from_fn(|i| gdn::sample(324 * t + j * 4 + i))])
                .collect();
            let mut reference: Option<Vec<Branch>> = None;
            for offset in 0..3 {
                let mode = (t + offset) % 3;
                FUSE_GATE.set(mode > 0);
                MIX_STREAMS.set(mode > 0);
                for m in &mut mixes {
                    assert_eq!(m.pack16(mode == 2, false), 0);
                }
                let mut out = Vec::with_capacity(81);
                let start = Instant::now();
                for (m, x) in mixes.iter().zip(&inputs) {
                    let [y] = m.mix(x);
                    out.push(y);
                }
                let us = start.elapsed().as_micros();
                if t >= 3 {
                    times[mode].push(us);
                }
                if let Some(expected) = &reference {
                    for (a, b) in out.iter().zip(expected) {
                        assert!(a
                            .input
                            .iter()
                            .chain(&a.inject)
                            .zip(b.input.iter().chain(&b.inject))
                            .all(|(x, y)| x.is_finite() && x.to_bits() == y.to_bits()));
                    }
                } else {
                    reference = Some(out);
                }
            }
        }
        let med = times.map(|mut v| {
            v.sort_unstable();
            (v[8] + v[9]) as f64 / 2.
        });
        println!(
            "hc16_stream_bytes={bytes} pack_ms={pack_ms} threads=4 base_streams_panel_us={med:?}"
        );
    });
}

#[cfg(all(
    test,
    feature = "runtime",
    target_arch = "x86_64",
    target_feature = "avx512vnni",
    target_feature = "avx512vl",
    target_feature = "f16c",
    target_feature = "fma"
))]
fn check_hc_rows(a: &[Branch], b: &[Branch]) {
    assert_eq!(a.len(), b.len());
    for (a, b) in a.iter().zip(b) {
        assert!(a
            .input
            .iter()
            .chain(&a.inject)
            .zip(b.input.iter().chain(&b.inject))
            .all(|(x, y)| x.is_finite() && x.to_bits() == y.to_bits()));
    }
}

#[cfg(all(
    test,
    feature = "runtime",
    target_arch = "x86_64",
    target_feature = "avx512vnni",
    target_feature = "avx512vl",
    target_feature = "f16c",
    target_feature = "fma"
))]
#[test]
fn hc6_release_preserves_single_and_batch() {
    for threads in [1, 4] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .stack_size(8 << 20)
            .build()
            .unwrap();
        pool.install(|| {
            for rows in [256, 260] {
                let (mut m, _) = hc_fixture();
                m.down.rows = rows;
                m.down.blocks.make_mut().truncate(rows * 256);
                let x: [Residual; 6] =
                    std::array::from_fn(|i| std::array::from_fn(|s| gdn::sample(4 * i + s)));
                let single = std::array::from_ref(&x[2]);
                let a = m.mix(single);
                let b = m.mix(&x);
                for (one, six) in [(true, false), (false, true), (false, false)] {
                    m.pack16(one, six);
                    assert_eq!(m.release_raw(), 0);
                }
                m.pack16(true, true);
                check_hc_rows(&a, &m.mix(single));
                check_hc_rows(&b, &m.mix(&x));
                assert_eq!(m.release_raw(), 4456448);
                assert_eq!(m.release_raw(), 0);
                assert_eq!(m.up.blocks.make_mut().capacity(), 0);
                assert_eq!(m.down.blocks.len(), (rows - 256) * 256);
                check_hc_rows(&a, &m.mix(single));
                check_hc_rows(&b, &m.mix(&x));
                check_hc_rows(&b, &m.mix6_parallel(&x));
            }
        });
    }
}

#[cfg(all(
    test,
    feature = "runtime",
    target_arch = "x86_64",
    target_feature = "avx512vnni",
    target_feature = "avx512vl",
    target_feature = "f16c",
    target_feature = "fma"
))]
#[test]
#[ignore = "stream 80 synthetic attention and FFN residual mixes"]
fn profile_hc6_stream() {
    assert!(std::env::var_os("QROX_FIRST_SHARD").is_none());
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .stack_size(8 << 20)
        .build()
        .unwrap();
    pool.broadcast(|_| {
        crate::shared::SIMD_QUANT.set(true);
        crate::parallel::PACK_MIN_ROWS.set(0);
        crate::parallel::vnni::ZMM.set(true);
    });
    pool.install(|| {
        let mut mixes: Vec<_> = (0..80).map(|_| hc_fixture().0).collect();
        let pairs = std::env::var_os("QROX_PROFILE_HC_PAIRS").is_some();
        let start = Instant::now();
        let bytes: usize = mixes.iter_mut().map(|m| m.pack16(!pairs, !pairs)).sum();
        let pack_ms = start.elapsed().as_millis();
        assert_eq!(bytes, if pairs { 0 } else { 80 * 4456448 });
        let modes = if pairs { 4 } else { 3 };
        let mut times = vec![vec![]; modes];
        for t in 0..7 * modes {
            let inputs: Vec<[Residual; 6]> = (0..80)
                .map(|j| {
                    std::array::from_fn(|i| {
                        std::array::from_fn(|s| gdn::sample((80 * t + j) * 24 + i * 4 + s))
                    })
                })
                .collect();
            let mut reference: Option<Vec<Branch>> = None;
            for offset in 0..modes {
                let mode = (t + offset) % modes;
                if pairs {
                    pool.broadcast(|_| {
                        FUSE_GATE6.set(mode >= 2);
                        crate::parallel::vnni::SHAPES.set(Some([3 + mode % 2, 3, 3]));
                    });
                } else {
                    FUSE_GATE6.set(mode != 0);
                    for m in &mut mixes {
                        assert_eq!(m.pack16(mode == 2, mode == 2), 0);
                    }
                }
                let mut out = Vec::with_capacity(480);
                let start = Instant::now();
                for (m, x) in mixes.iter().zip(&inputs) {
                    out.extend(m.mix6_parallel(x));
                }
                let us = start.elapsed().as_micros();
                if t >= modes {
                    times[mode].push(us);
                }
                if let Some(expected) = &reference {
                    check_hc_rows(expected, &out);
                } else {
                    reference = Some(out);
                }
            }
            if !pairs && t == 20 {
                let mut released = 0;
                for m in &mut mixes {
                    m.pack16(true, true);
                    released += m.release_raw();
                }
                assert_eq!(released, bytes);
                for ((m, x), expected) in mixes
                    .iter()
                    .zip(&inputs)
                    .zip(reference.unwrap().chunks_exact(6))
                {
                    check_hc_rows(expected, &m.mix6_parallel(x));
                }
            }
        }
        let med: Vec<_> = times
            .into_iter()
            .map(|mut v| {
                v.sort_unstable();
                let mid = v.len() / 2;
                (v[mid - 1] + v[mid]) as f64 / 2.
            })
            .collect();
        let labels = if pairs {
            "zmm4_pairs_fused_zmm4_fused_pairs"
        } else {
            "base_fused_panel"
        };
        println!("hc6_stream_bytes={bytes} pack_ms={pack_ms} threads=4 {labels}_us={med:?}");
    });
}

#[cfg(all(test, feature = "runtime"))]
fn check_hc_error(a: &Branch, b: &Branch) -> f32 {
    assert_eq!(a.inject, b.inject);
    let mut err = 0f32;
    for (x, y) in a.input.iter().zip(&b.input) {
        let diff = (x - y).abs();
        assert!(diff == 0., "{x} vs {y}");
        err = err.max(diff);
    }
    err
}

#[cfg(all(test, feature = "runtime"))]
#[test]
#[ignore = "release timings, optional QROX_FIRST_SHARD"]
fn profile_hc_rms4() {
    fn run<const N: usize>(mix: &Mix, real: bool) {
        let rows: [Residual; N] =
            std::array::from_fn(|i| std::array::from_fn(|s| gdn::sample(i * 4 + s)));
        for fused in [false, true] {
            FUSE_GATE.set(fused);
            FUSE_GATE6.set(fused);
            HC_RMS4.set(false);
            let reference = mix.mix(&rows);
            let mut times = [vec![], vec![]];
            let mut err = 0f32;
            for i in 0..108 {
                let enabled = matches!(i % 4, 1 | 2);
                HC_RMS4.set(enabled);
                let start = Instant::now();
                let out = mix.mix(std::hint::black_box(&rows));
                let elapsed = start.elapsed();
                for (a, b) in reference.iter().zip(&out) {
                    err = err.max(check_hc_error(a, b));
                }
                if i >= 8 {
                    times[enabled as usize].push(elapsed);
                }
            }
            let [scalar, four] = times.map(|mut t| {
                t.sort_unstable();
                (t[24] + t[25]).as_secs_f64() * 5e5
            });
            println!("hc_rms4 real={real} n={N} fused={fused} scalar_us={scalar:.2} four_us={four:.2} max_abs={err:e}");
        }
    }
    let (mix, real) = hc_fixture();
    rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .stack_size(8 << 20)
        .build()
        .unwrap()
        .install(|| {
            run::<1>(&mix, real);
            run::<6>(&mix, real);
        });
}

#[cfg(all(test, feature = "runtime"))]
#[test]
fn gate_blocks_match_staged_activation() {
    fn check<const N: usize>() {
        let low: Vec<[f32; N]> = (0..260)
            .map(|j| std::array::from_fn(|i| ((37 * j + 53 * i) % 257) as f32 - 128.))
            .collect();
        for column in 0..N {
            let staged: Vec<_> = low[..256].iter().map(|row| {
                let v = row[column] * 0.25;
                v * sigmoid(v)
            }).collect();
            for (k, chunk) in staged.as_chunks::<32>().0.iter().enumerate() {
                assert!(Mix::gate_block(&low, column, k) == quant(chunk));
            }
        }
    }
    check::<1>();
    check::<2>();
    check::<3>();
    check::<4>();
    check::<5>();
    check::<6>();
}

#[cfg(all(test, feature = "runtime"))]
#[test]
#[ignore = "release timings, optional QROX_FIRST_SHARD"]
fn profile_direct_gate2() {
    let (mix, real) = hc_fixture();
    rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .stack_size(8 << 20)
        .build()
        .unwrap()
        .install(|| {
            let rows: [Residual; 2] =
                std::array::from_fn(|i| std::array::from_fn(|s| gdn::sample(i * 4 + s)));
            FUSE_GATE2.set(true);
            let dual = std::env::var_os("QROX_DUAL_GATE").as_deref() == Some("1".as_ref());
            DUAL_GATE.set(dual);
            DUAL_GATE_CALLS.set(0);
            let reference = mix.mix_parallel(&rows);
            let mut times = [vec![], vec![]];
            for i in 0..408 {
                let direct = matches!(i % 8, 1 | 2 | 4 | 7);
                DIRECT_GATE2.set(direct);
                let start = Instant::now();
                let out = mix.mix_parallel(std::hint::black_box(&rows));
                let elapsed = start.elapsed();
                for (a, b) in reference.iter().zip(&out) {
                    assert_eq!(a.input.map(f32::to_bits), b.input.map(f32::to_bits));
                    assert_eq!(a.inject.map(f32::to_bits), b.inject.map(f32::to_bits));
                }
                if i >= 8 {
                    times[direct as usize].push(elapsed);
                }
            }
            let [base, direct] = times.map(|mut t| {
                t.sort_unstable();
                (t[99] + t[100]).as_secs_f64() * 5e5
            });
            let packed = DUAL_GATE_CALLS.get();
            if dual { assert_eq!(packed, 409); }
            println!("gate2 real={real} base_us={base:.2} direct_us={direct:.2} packed={packed}");
        });
}

#[cfg(all(test, feature = "runtime"))]
#[test]
#[ignore = "release timings, optional QROX_FIRST_SHARD"]
fn profile_hc_sigmoid() {
    fn run<const N: usize>(mix: &Mix, real: bool) {
        let rows: [Residual; N] =
            std::array::from_fn(|i| std::array::from_fn(|s| gdn::sample(i * 4 + s)));
        FUSE_GATE.set(true);
        FUSE_GATE2.set(true);
        FUSE_GATE34.set(true);
        FUSE_GATE6.set(true);
        let eval = || {
            if N == 1 {
                mix.mix(std::hint::black_box(&rows))
            } else {
                mix.mix_parallel(std::hint::black_box(&rows))
            }
        };
        let reference = eval();
        let mut times = [vec![], vec![]];
        let mut max_err = 0f32;
        for i in 0..168 {
            let enabled = matches!(i % 8, 1 | 2 | 4 | 7);
            rayon::broadcast(|_| crate::silu::HC.set(enabled));
            let start = Instant::now();
            let out = eval();
            let elapsed = start.elapsed();
            for (a, b) in reference.iter().zip(&out) {
                assert_eq!(a.inject, b.inject);
                for (&x, &y) in a.input.iter().zip(&b.input) {
                    assert!((x - y).abs() <= 2e-6 * x.abs().max(1.));
                    max_err = max_err.max((x - y).abs());
                }
            }
            if i >= 8 {
                times[enabled as usize].push(elapsed);
            }
        }
        rayon::broadcast(|_| crate::silu::HC.set(false));
        let [scalar, simd] = times.map(|mut t| {
            t.sort_unstable();
            (t[39] + t[40]).as_secs_f64() * 5e5
        });
        println!("hc_sigmoid real={real} width={N} scalar_us={scalar:.2} simd_us={simd:.2} max_err={max_err:e}");
    }
    assert!(crate::silu::AVAILABLE);
    let (mix, real) = hc_fixture();
    rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .stack_size(8 << 20)
        .build()
        .unwrap()
        .install(|| {
            run::<1>(&mix, real);
            run::<2>(&mix, real);
            run::<3>(&mix, real);
            run::<6>(&mix, real);
        });
}

#[cfg(all(
    test, feature = "runtime", target_arch = "x86_64",
    target_feature = "avx512vnni", target_feature = "avx512vl",
    target_feature = "f16c", target_feature = "fma"
))]
#[test]
#[ignore = "compare two-position panel projection with raw rows on AVX-512"]
fn panel_pair_mix_prefix_matches_full_tile() {
    rayon::ThreadPoolBuilder::new().num_threads(4).stack_size(8 << 20).build().unwrap().install(|| {
        FUSE_GATE2.set(true);
        REUSE_MIX.set(true);
        HC_PAIR_HITS.set(0);
        for down in [260, 256] {
            let (mut mix, real) = hc_fixture();
            let bytes = mix.pack16(true, false);
            mix.down.rows = down;
            mix.down.blocks.make_mut().truncate(down * 256);
            let rows: [Residual; 2] =
                std::array::from_fn(|i| std::array::from_fn(|s| gdn::sample(i * 4 + s)));
            HC_PAIR_DOWN.set(false);
            let reference = mix.mix_parallel(&rows);
            let mut times = [vec![], vec![]];
            for i in 0..208 {
                let panel = matches!(i % 4, 1 | 2);
                HC_PAIR_DOWN.set(panel);
                let start = Instant::now();
                let out = mix.mix_parallel(std::hint::black_box(&rows));
                let elapsed = start.elapsed();
                for (a, b) in reference.iter().zip(&out) {
                    assert_eq!(a.input.map(f32::to_bits), b.input.map(f32::to_bits));
                    assert_eq!(a.inject.map(f32::to_bits), b.inject.map(f32::to_bits));
                }
                if i >= 8 {
                    times[panel as usize].push(elapsed);
                }
            }
            let [raw, panel] = times.map(|mut t| {
                t.sort_unstable();
                (t[49] + t[50]).as_secs_f64() * 5e5
            });
            println!("hc_pair real={real} rows={down} bytes={bytes} raw_us={raw:.2} panel_us={panel:.2}");

            mix.pack16(true, true);
            assert_eq!(mix.release_raw(), 4456448);
            HC_PAIR_DOWN.set(false);
            assert!(!mix.can_mix_prefix(2));
            HC_PAIR_DOWN.set(true);
            assert!(mix.can_mix_prefix(2));
            assert!(!mix.can_mix_prefix(3));
            let six: [Residual; 6] =
                std::array::from_fn(|i| std::array::from_fn(|s| gdn::sample(i * 4 + s)));
            let mut times = [vec![], vec![]];
            for i in 0..208 {
                let pair = matches!(i % 4, 1 | 2);
                let start = Instant::now();
                let out = if pair {
                    mix.mix_prefix(&six, 2, true)
                } else {
                    mix.mix6_parallel(&six)
                };
                let elapsed = start.elapsed();
                check_hc_rows(&reference, &out[..2]);
                if i >= 8 {
                    times[pair as usize].push(elapsed);
                }
            }
            HC_SHORT.set(true);
            HC_SHORT_HITS.set([0; 3]);
            let full = mix.mix6_parallel(&six);
            for width in 3..=5 {
                assert!(mix.can_mix_prefix(width));
                let mut times = [vec![], vec![]];
                for i in 0..108 {
                    let short = matches!(i % 4, 1 | 2);
                    let start = Instant::now();
                    let out = if short {
                        mix.mix_prefix(&six, width, true)
                    } else {
                        mix.mix6_parallel(&six)
                    };
                    let elapsed = start.elapsed();
                    check_hc_rows(&full[..width], &out[..width]);
                    if i >= 8 {
                        times[short as usize].push(elapsed);
                    }
                }
                let [full_us, short_us] = times.map(|mut t| {
                    t.sort_unstable();
                    (t[24] + t[25]).as_secs_f64() * 5e5
                });
                println!("hc_short rows={down} width={width} full_us={full_us:.2} short_us={short_us:.2}");
            }
            assert_eq!(HC_SHORT_HITS.get(), [54; 3]);
            HC_SHORT.set(false);
            let [six, pair] = times.map(|mut t| {
                t.sort_unstable();
                (t[49] + t[50]).as_secs_f64() * 5e5
            });
            println!("hc_released real={real} rows={down} six_us={six:.2} pair_us={pair:.2}");
        }
        assert_eq!(HC_PAIR_HITS.get(), 416);
    });
}
