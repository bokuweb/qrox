//! Two-bit shortlist for MTP proposals only. Each byte stores one weight
//! from four consecutive dot-product groups in the same row.
use super::*;
const K: usize = 128;
#[repr(C, align(64))]
struct Tile {
    data: [[u8; 128]; B],
    scales: [[[u8; 2]; 16]; B],
}
impl Tile {
    fn pack(w: &[Block]) -> Self {
        let mut t = Self {
            data: [[0; 128]; B],
            scales: [[[0; 2]; 16]; B],
        };
        for (r, row) in w.chunks_exact(B).enumerate() {
            for (b, block) in row.iter().enumerate() {
                t.scales[b][r] = block.scale;
                for (i, &v) in block.values.iter().enumerate() {
                    let bin = (v as u8 ^ 128) >> 6;
                    t.data[b][i / 16 * 64 + r * 4 + i % 4] |= bin << (2 * (i / 4 % 4));
                }
            }
        }
        t
    }
    #[cfg(any(
        test,
        not(all(
            target_arch = "x86_64",
            target_feature = "avx512vnni",
            target_feature = "f16c",
            target_feature = "fma"
        ))
    ))]
    #[allow(dead_code)]
    fn reference(&self, x: &[Block]) -> [f32; 16] {
        std::array::from_fn(|r| {
            let mut sum = 0f32;
            for (b, a) in x.iter().enumerate() {
                let mut dot = 0;
                for (i, &v) in a.values.iter().enumerate() {
                    let bin = (self.data[b][i / 16 * 64 + r * 4 + i % 4] >> (2 * (i / 4 % 4))) & 3;
                    dot += (2 * bin as i32 - 3) * v as i32;
                }
                sum = (dot as f32).mul_add(q8::half(a.scale) * q8::half(self.scales[b][r]), sum);
            }
            sum
        })
    }
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "dotprod",
        target_endian = "little"
    ))]
    #[inline]
    fn neon(&self, x: &[Block], bias: &[i32; B]) -> [f32; 16] {
        use std::arch::aarch64::*;
        // SAFETY: each half-block contains four groups of four rows, with
        // four packed bytes per row. Loads stay inside the corresponding
        // 64-byte group, 16-byte activation and 16-element scale array.
        unsafe {
            let mut acc = [vdupq_n_f32(0.); 4];
            let mask = vdupq_n_u8(3);
            for (b, a) in x.iter().enumerate() {
                let mut dots = [vdupq_n_s32(0); 4];
                for g in 0..2 {
                    let y = vld1q_s8(a.values.as_ptr().add(g * 16));
                    for (r, dot) in dots.iter_mut().enumerate() {
                        let w = vld1q_u8(self.data[b].as_ptr().add(g * 64 + r * 16));
                        macro_rules! lane {
                            ($i:literal,$v:expr) => {
                                *dot = vdotq_laneq_s32::<$i>(
                                    *dot,
                                    vreinterpretq_s8_u8(vandq_u8($v, mask)),
                                    y,
                                );
                            };
                        }
                        lane!(0, w);
                        lane!(1, vshrq_n_u8::<2>(w));
                        lane!(2, vshrq_n_u8::<4>(w));
                        lane!(3, vshrq_n_u8::<6>(w));
                    }
                }
                for r in 0..4 {
                    let centered = vaddq_s32(vaddq_s32(dots[r], dots[r]), vdupq_n_s32(bias[b]));
                    let halves = vld1_u16(self.scales[b].as_ptr().add(r * 4).cast());
                    let scales: float32x4_t;
                    std::arch::asm!("fcvtl {s:v}.4s, {h:v}.4h",s=out(vreg) scales,h=in(vreg) halves, options(pure,nomem,nostack));
                    acc[r] = vfmaq_f32(
                        acc[r],
                        vcvtq_f32_s32(centered),
                        vmulq_n_f32(scales, q8::half(a.scale)),
                    );
                }
            }
            let mut out = [0.; 16];
            for (r, v) in acc.into_iter().enumerate() {
                vst1q_f32(out.as_mut_ptr().add(r * 4), v);
            }
            out
        }
    }
    #[inline]
    fn score<const SPLIT: bool>(&self, x: &[Block], bias: &[i32; B]) -> [f32; 16] {
        #[cfg(not(all(
            target_arch = "x86_64",
            target_feature = "avx512vnni",
            target_feature = "f16c",
            target_feature = "fma"
        )))]
        {
            #[cfg(all(
                target_arch = "aarch64",
                target_feature = "dotprod",
                target_endian = "little"
            ))]
            {
                self.neon(x, bias)
            }
            #[cfg(not(all(
                target_arch = "aarch64",
                target_feature = "dotprod",
                target_endian = "little"
            )))]
            {
                let _ = bias;
                self.reference(x)
            }
        }
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512vnni",
            target_feature = "f16c",
            target_feature = "fma"
        ))]
        // SAFETY: each 64-byte group is aligned by Tile and each scale row holds
        // sixteen halves. The caller validates the input length before dispatch.
        unsafe {
            use std::arch::x86_64::*;
            let mask = _mm512_set1_epi8(3);
            let mut acc = _mm512_setzero_ps();
            for (b, a) in x.iter().enumerate() {
                let mut partial = [_mm512_setzero_si512(); 2];
                for g in 0..2 {
                    let dots = &mut partial[if SPLIT { g } else { 0 }];
                    let w = _mm512_load_si512(self.data[b].as_ptr().add(g * 64).cast());
                    macro_rules! group {
                        ($i:literal) => {{
                            let p = a
                                .values
                                .as_ptr()
                                .add(g * 16 + 4 * $i)
                                .cast::<i32>()
                                .read_unaligned();
                            let v = _mm512_and_si512(_mm512_srli_epi32::<{ 2 * $i }>(w), mask);
                            *dots = _mm512_dpbusd_epi32(*dots, v, _mm512_set1_epi32(p));
                        }};
                    }
                    group!(0);
                    group!(1);
                    group!(2);
                    group!(3);
                }
                let dots = _mm512_add_epi32(partial[0], partial[1]);
                // The common factor 32 in {-96,-32,32,96} does not affect ranks.
                let centered =
                    _mm512_add_epi32(_mm512_add_epi32(dots, dots), _mm512_set1_epi32(bias[b]));
                let d = _mm512_cvtph_ps(_mm256_loadu_si256(self.scales[b].as_ptr().cast()));
                acc = _mm512_fmadd_ps(
                    _mm512_cvtepi32_ps(centered),
                    _mm512_mul_ps(d, _mm512_set1_ps(q8::half(a.scale))),
                    acc,
                );
            }
            let mut out = [0.; 16];
            _mm512_storeu_ps(out.as_mut_ptr(), acc);
            out
        }
    }
}
fn bias(x: &[Block]) -> [i32; B] {
    std::array::from_fn(|i| -3 * x[i].values.iter().map(|&v| v as i32).sum::<i32>())
}
// Each GGUF BPE character represents one byte, including bytes remapped
// above Latin-1. Ignore partial UTF-8 at token boundaries.
fn japanese_ids(vocab: &[&str], start: usize) -> Vec<usize> {
    let mut decode = [0xff; 324];
    let mut remap = 256;
    for b in 0u8..=255 {
        if matches!(b, 33..=126 | 161..=172 | 174..=255) {
            decode[b as usize] = b;
        } else {
            decode[remap] = b;
            remap += 1;
        }
    }
    let mut bytes = Vec::new();
    vocab.iter().enumerate().skip(start).filter_map(|(id, word)| {
        bytes.clear();
        bytes.extend(word.chars().map(|c| decode.get(c as usize).copied().unwrap_or(0xff)));
        let mut chars = bytes.utf8_chunks().flat_map(|part| part.valid().chars());
        let first = chars.next()?;
        let kana = |c| ('ぁ'..='ヿ').contains(&c);
        (kana(first) || (('一'..='鿿').contains(&first) && bytes.len() == 3)
            || chars.any(kana)).then_some(id)
    }).collect()
}

struct SparseTile {
    tile: Tile,
    ids: [usize; 16],
}

pub(crate) struct Shortlist {
    sparse: Vec<SparseTile>,
    sparse_masks: Vec<u16>,
    pub(crate) auto_japanese: bool,
    tiles: Vec<Tile>,
    prefix: usize,
    adaptive: bool,
    recent_exclude: Option<[u64; 4]>,
    pub(crate) cluster: bool,
    pub(crate) joint_scan: bool,
    pub(crate) tree_topk: bool,
    calls: AtomicUsize,
}
impl Shortlist {
    pub fn pack(w: &[Block]) -> Option<Self> {
        if w.is_empty() || !w.len().is_multiple_of(B * 16) {
            return None;
        }
        Some(Self {
            sparse: Vec::new(),
            sparse_masks: Vec::new(),
            auto_japanese: false,
            adaptive: false,
            recent_exclude: None,
            cluster: false,
            joint_scan: false,
            tree_topk: false,
            prefix: w.len() / (B * 16),
            tiles: w.par_chunks_exact(B * 16).map(Tile::pack).collect(),
            calls: 0.into(),
        })
    }
    pub(crate) fn set_rows(&mut self, rows: usize, adaptive: bool) -> std::io::Result<()> {
        if rows < K || !rows.is_multiple_of(16) || rows / 16 > self.tiles.len() {
            return Err(std::io::ErrorKind::InvalidInput.into());
        }
        if adaptive && rows / 16 == self.tiles.len() {
            return Err(std::io::ErrorKind::InvalidInput.into());
        }
        self.sparse.clear();
        self.sparse_masks.clear();
        self.auto_japanese = false;
        self.adaptive = adaptive;
        self.recent_exclude = None;
        self.prefix = rows / 16;
        Ok(())
    }

    pub(crate) fn add_japanese(&mut self, w: &[Block], vocab: &[&str]) -> std::io::Result<usize> {
        if vocab.len() != self.tiles.len() * 16 || w.len() != vocab.len() * B {
            return Err(std::io::ErrorKind::InvalidInput.into());
        }
        let ids = japanese_ids(vocab, self.prefix * 16);
        self.pack_sparse(w, &ids);
        Ok(ids.len())
    }

    fn pack_sparse(&mut self, w: &[Block], ids: &[usize]) {
        self.sparse_masks = vec![0; self.tiles.len()];
        for &id in ids {
            self.sparse_masks[id / 16] |= 1 << (id % 16);
        }
        self.sparse = ids.par_chunks(16).map(|chunk| {
            let mut ids = [usize::MAX; 16];
            ids[..chunk.len()].copy_from_slice(chunk);
            let mut data = Vec::with_capacity(16 * B);
            for id in ids {
                let start = if id == usize::MAX { 0 } else { id * B };
                data.extend_from_slice(&w[start..start + B]);
            }
            SparseTile { tile: Tile::pack(&data), ids }
        }).collect();
    }

    pub(crate) fn recent_window(&mut self, vocab: &[&str]) {
        self.recent_exclude = Some(["<|im_start|>", "<|im_end|>", "<think>", "</think>"]
            .map(|word| vocab.iter().position(|&v| v == word).map_or(u64::MAX, |i| i as u64)));
    }

    // A previously unseen tile outside the prefix was unavailable to the
    // restricted draft. Only count misses in committed output, never guesses.
    pub(crate) fn should_expand(&self, tokens: &[u64], start: usize) -> bool {
        // ds4-style window includes the prompt and repeated out-of-range tokens.
        if let Some(exclude) = self.recent_exclude {
            let outside = (self.prefix * 16) as u64..(self.tiles.len() * 16) as u64;
            return tokens.iter().rev().take(32)
                .filter(|id| outside.contains(*id) && !exclude.contains(*id))
                .nth(1).is_some();
        }
        if !self.adaptive {
            return false;
        }
        self.new_tiles(tokens, start, 16, 2)
    }

    // Only committed tokens can reveal gaps in the preceding draft's
    // vocabulary. A tile seen in the prompt was already available.
    pub(crate) fn new_tiles(&self, tokens: &[u64], start: usize, window: usize, limit: usize) -> bool {
        let recent = start.max(tokens.len().saturating_sub(window));
        (recent..tokens.len())
            .rev()
            .filter(|&i| {
                let tile = tokens[i] / 16;
                (self.prefix as u64..self.tiles.len() as u64).contains(&tile)
                    && !tokens[..i].iter().any(|t| *t / 16 == tile)
            })
            .take(limit)
            .count() == limit
    }

    pub(crate) fn history_tiles(&self, tokens: &[u64]) -> Vec<usize> {
        if self.prefix == self.tiles.len() {
            return Vec::new();
        }
        let mut ids: Vec<_> = tokens.iter().map(|&t| (t / 16) as usize)
            .filter(|i| (self.prefix..self.tiles.len()).contains(i)).collect();
        ids.sort_unstable();
        ids.dedup();
        if self.cluster {
            extend_cluster(&mut ids, self.prefix, self.tiles.len());
        }
        ids
    }

    // History tiles are sorted and unique. Two tiles with at least half
    // Japanese candidates distinguish a run of text from isolated symbols.
    fn use_sparse(&self, extra: &[usize]) -> bool {
        !self.sparse.is_empty() && (!self.auto_japanese || extra.iter()
            .filter(|&&tile| self.sparse_masks[tile].count_ones() >= 8)
            .take(2).count() == 2)
    }

    pub(crate) fn prefix_tiles(&self) -> usize {
        self.prefix
    }

    pub(crate) fn covers(&self, id: usize, extra: &[usize]) -> bool {
        id / 16 < self.prefix || extra.binary_search(&(id / 16)).is_ok()
            || (self.use_sparse(extra) && self.sparse_masks[id / 16] & (1 << (id % 16)) != 0)
    }

    pub(crate) fn rows(&self, extra: &[usize]) -> usize {
        self.row_plan(extra).0
    }

    pub(crate) fn row_plan(&self, extra: &[usize]) -> (usize, bool) {
        let expanded = self.use_sparse(extra);
        let sparse = if expanded { self.sparse.len() } else { 0 };
        ((self.prefix + extra.len() + sparse) * 16, expanded)
    }

    pub fn bytes(&self) -> usize {
        std::mem::size_of_val(&self.tiles[..]) + std::mem::size_of_val(&self.sparse[..])
            + std::mem::size_of_val(&self.sparse_masks[..])
    }
    pub fn take_stats(&self) -> [usize; 3] {
        let n = self.calls.swap(0, Relaxed);
        [n, n * K.min(self.tiles.len() * 16), 0]
    }
    pub fn propose(&self, w: &[Block], x: &[Block]) -> std::io::Result<u64> {
        self.rank::<false>(w, x).map(|v| v.0)
    }
    // The margin only describes the reranked shortlist, never target confidence.
    pub(crate) fn rank<const GAP: bool>(
        &self,
        w: &[Block],
        x: &[Block],
    ) -> std::io::Result<(u64, f32)> {
        self.score::<GAP, false>(w, x).map(|(id, gap, _)| (id, gap))
    }

    pub(crate) fn score<const GAP: bool, const MASS: bool>(
        &self,
        w: &[Block],
        x: &[Block],
    ) -> std::io::Result<(u64, f32, f32)> {
        self.scan::<GAP, MASS, false>(w, x, None, Some(&[]))
    }

    pub(crate) fn scan<const GAP: bool, const MASS: bool, const SPLIT: bool>(
        &self,
        w: &[Block],
        x: &[Block],
        candidates: Option<&mut Vec<usize>>,
        extra: Option<&[usize]>,
    ) -> std::io::Result<(u64, f32, f32)> {
        self.scan_rows::<GAP, MASS, SPLIT>(w, x, candidates, extra, false)
    }

    pub(crate) fn live_mass(
        &self,
        w: &[Block],
        x: &[Block],
        probes: Option<&mut Vec<usize>>,
        extra: Option<&[usize]>,
    ) -> std::io::Result<(u64, f32, f32)> {
        self.scan_rows::<true, true, false>(w, x, probes, extra, true)
    }

    fn scan_rows<const GAP: bool, const MASS: bool, const SPLIT: bool>(
        &self,
        w: &[Block],
        x: &[Block],
        mut candidates: Option<&mut Vec<usize>>,
        extra: Option<&[usize]>,
        live: bool,
    ) -> std::io::Result<(u64, f32, f32)> {
        if x.len() != B || w.len() != self.tiles.len() * 16 * B {
            return Err(std::io::ErrorKind::InvalidInput.into());
        }
        let bias = bias(x);
        let (prefix, extra) = match extra {
            Some(ids) => (self.prefix, ids),
            None => (self.tiles.len(), &[][..]),
        };
        // Include history windows in the same parallel top-K reduction. A
        // local loser already has K better rows in its own chunk.
        let joint = self.joint_scan && !extra.is_empty();
        let dense = if joint { prefix + extra.len() } else { prefix };
        let sparse = prefix < self.tiles.len() && self.use_sparse(extra);
        let count = dense + if sparse && self.joint_scan { self.sparse.len() } else { 0 };
        let grain = count.div_ceil(4 * rayon::current_num_threads());
        let compare = |a: &(f32, usize), b: &(f32, usize)| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1));
        // Non-mass probes expose the unsorted shortlist, so keep its original order.
        let tree = MASS && self.tree_topk;
        let trim = |rows: &mut Vec<(f32, usize)>| {
            if rows.len() > K {
                rows.select_nth_unstable_by(K - 1, compare);
                rows.truncate(K);
            }
        };
        let pieces = (0..count.div_ceil(grain))
            .into_par_iter()
            .map(|piece| {
                let mut rows = Vec::with_capacity(2 * K);
                let mut floor = f32::NEG_INFINITY;
                let start = piece * grain;
                let end = count.min(start + grain);
                let mut push = |v: f32, id: usize| {
                    rows.push((v, id));
                    if rows.len() == 2 * K {
                        let cutoff = rows.select_nth_unstable_by(K - 1, compare).1 .0;
                        rows.truncate(K);
                        return Some(cutoff);
                    }
                    None
                };
                for offset in start..dense.min(end) {
                    let i = if offset < prefix { offset } else { extra[offset - prefix] };
                    for (r, v) in self.tiles[i].score::<SPLIT>(x, &bias).into_iter().enumerate() {
                        if v >= floor {
                            floor = push(v, i * 16 + r).unwrap_or(floor);
                        }
                    }
                }
                // Reject local losers before looking up overlap with history.
                for offset in dense.max(start)..end {
                    let tile = &self.sparse[offset - dense];
                    for (v, &id) in tile.tile.score::<SPLIT>(x, &bias).into_iter().zip(&tile.ids) {
                        if v >= floor && id != usize::MAX && extra.binary_search(&(id / 16)).is_err() {
                            floor = push(v, id).unwrap_or(floor);
                        }
                    }
                }
                if tree {
                    trim(&mut rows);
                }
                rows
            });
        // Each child already has at most K rows, with space for 2*K. A loser
        // has K better IDs in this subtree even when its score is tied.
        let mut best: Vec<_> = if tree {
            pieces.reduce_with(|mut a, b| {
                a.extend(b);
                trim(&mut a);
                a
            }).unwrap_or_default()
        } else {
            pieces.flat_map_iter(|rows| rows).collect()
        };
        // History tiles compete with prefix rows before the same exact Q8 rerank.
        if !joint && !extra.is_empty() {
            best.par_extend(extra.par_iter().flat_map_iter(|&i| {
                self.tiles[i].score::<SPLIT>(x, &bias).into_iter()
                    .enumerate().map(move |(r, v)| (v, i * 16 + r))
            }));
        }
        // A full scan already includes every sparse row. History tiles are
        // sorted and unique. Count a repeated ID only once in probability mass.
        if sparse && !self.joint_scan {
            best.par_extend(self.sparse.par_iter().flat_map_iter(|tile| {
                tile.tile.score::<SPLIT>(x, &bias).into_iter().zip(tile.ids)
                    .filter(|&(_, id)| id != usize::MAX && extra.binary_search(&(id / 16)).is_err())
            }));
        }
        trim(&mut best);
        if !MASS {
            if let Some(ids) = candidates.as_deref_mut() {
                ids.clear();
                ids.extend(best.iter().map(|&(_, id)| id));
            }
        }
        // Reporting ranked probabilities is a post-generation diagnostic.
        if live || !MASS || candidates.is_none() {
            self.calls.fetch_add(1, Relaxed);
        }
        let scores = best
            .par_iter()
            .with_min_len(16)
            .map(|&(_, id)| {
                let mut y = [0.];
                q8::matvec(&w[id * B..][..B], x, &mut y);
                (y[0], id)
            })
            .filter(|v| v.0.is_finite());
        if MASS {
            // Indexed order makes the sum independent of Rayon work stealing.
            let mut rows: Vec<_> = scores.collect();
            rows.sort_unstable_by(compare);
            // Replay needs all ranks. Live verification only probes the
            // leading alternatives and still uses all rows for confidence.
            if let Some(ids) = candidates {
                ids.clear();
                ids.extend(rows.iter().take(if live { 16 } else { K }).map(|&(_, id)| id));
            }
            let &(top, id) = rows.first().ok_or(std::io::ErrorKind::InvalidData)?;
            let gap = rows.get(1).map_or(0., |r| top - r.0);
            let mass = rows.iter().map(|r| (r.0 - top).exp()).sum::<f32>();
            return Ok((id as u64, gap, mass.recip()));
        }
        if !GAP {
            return scores
                .min_by(compare)
                .map(|v| (v.1 as u64, 0., 1.))
                .ok_or_else(|| std::io::ErrorKind::InvalidData.into());
        }
        scores
            .map(|v| (v, f32::NEG_INFINITY))
            .reduce_with(|a, b| {
                let (winner, other) = if compare(&a.0, &b.0).is_gt() {
                    (b, a)
                } else {
                    (a, b)
                };
                (winner.0, winner.1.max(other.0 .0))
            })
            .map(|((score, id), second)| {
                (
                    id as u64,
                    if second.is_finite() {
                        score - second
                    } else {
                        0.
                    },
                    1.,
                )
            })
            .ok_or_else(|| std::io::ErrorKind::InvalidData.into())
    }
}

// The draft can afford one extra 8192-row window. Center it on the
// densest run of distinct history tiles, ignoring repetition and guesses.
fn extend_cluster(ids: &mut Vec<usize>, prefix: usize, end: usize) {
    const WIDTH: usize = 512;
    let mut left = 0;
    let mut best = 2;
    let mut center = None;
    for (right, &tile) in ids.iter().enumerate() {
        while tile - ids[left] >= WIDTH {
            left += 1;
        }
        let count = right + 1 - left;
        if count > best {
            best = count;
            center = Some(ids[left].midpoint(tile));
        }
    }
    if let Some(mid) = center {
        let start = mid.saturating_sub(WIDTH / 2).max(prefix);
        ids.extend(start..end.min(start + WIDTH));
        ids.sort_unstable();
        ids.dedup();
    }
}

#[test]
fn draft_cluster_stays_inside_vocabulary() {
    let mut ids = vec![100, 612, 613];
    extend_cluster(&mut ids, 100, 2000);
    assert_eq!(ids, [100, 612, 613]);
    ids.push(614);
    extend_cluster(&mut ids, 100, 615);
    assert_eq!(ids, [100].into_iter().chain(357..615).collect::<Vec<_>>());
    let mut ids = vec![100, 101, 102, 1999];
    extend_cluster(&mut ids, 100, 2000);
    assert_eq!(ids, (100..612).chain([1999]).collect::<Vec<_>>());
}

#[test]
fn packed_scores_and_selection() {
    let mut rng = 1u32;
    let mut block = || Block {
        scale: (0x1800u16 | ((rng >> 16) as u16 & 0x83ff)).to_le_bytes(),
        values: std::array::from_fn(|_| {
            rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
            (rng >> 24) as i8
        }),
    };
    let w: Vec<_> = (0..B * 1024).map(|_| block()).collect();
    let x = &w[B * 937..][..B];
    let mut restricted = Shortlist::pack(&w).unwrap();
    for n in [0, K - 16, K + 1, 1040] {
        assert!(restricted.set_rows(n, false).is_err());
    }
    restricted.set_rows(K, false).unwrap();
    assert!(restricted.propose(&w, x).unwrap() < K as u64);
    let extra = restricted.history_tiles(&[0, 937, 936, 937, 1024, u64::MAX]);
    assert_eq!(extra, [937 / 16]);
    assert_eq!(restricted.rows(&extra), K + 16);
    assert_eq!(restricted.scan::<true, true, false>(&w, x, None, Some(&extra)).unwrap().0, 937);
    for q in [x, &[Block { scale: [0; 2], values: [0; 32] }; B]] {
        let tiles: Vec<_> = (K / 16..64).filter(|&i| i % 3 != 0).collect();
        let scan = |head: &Shortlist| {
            let mut ranks = Vec::new();
            let result = head.scan::<true, true, false>(&w, q, Some(&mut ranks), Some(&tiles)).unwrap();
            (result, ranks)
        };
        let expected = scan(&restricted);
        for joint in [false, true] {
            restricted.joint_scan = joint;
            for tree in [false, true] {
                restricted.tree_topk = tree;
                assert_eq!(scan(&restricted), expected);
            }
        }
        restricted.tree_topk = false;
        restricted.joint_scan = false;
    }
    let mut selected: Vec<_> = (400..408).chain(800..808).collect();
    selected.push(937);
    restricted.pack_sparse(&w, &selected);
    restricted.auto_japanese = true;
    let one = restricted.history_tiles(&[400, 401, 400]);
    let two = restricted.history_tiles(&[400, 801]);
    assert_eq!(restricted.row_plan(&one), (K + 16, false));
    assert_eq!(restricted.row_plan(&two), (K + 64, true));
    assert!(!restricted.covers(937, &one));
    assert!(restricted.covers(937, &two));
    assert!(!restricted.covers(936, &two));
    assert!(restricted.covers(415, &one));
    assert_ne!(restricted.live_mass(&w, x, None, Some(&one)).unwrap().0, 937);
    assert_eq!(restricted.live_mass(&w, x, None, Some(&two)).unwrap().0, 937);
    restricted.set_rows(K, false).unwrap();
    restricted.pack_sparse(&w, &[937]);
    let mut ranks = Vec::new();
    let sparse = restricted.live_mass(&w, x, Some(&mut ranks), Some(&[])).unwrap();
    assert_eq!(sparse.0, 937);
    assert_eq!(restricted.rows(&[]), K + 16);
    let overlap = restricted.live_mass(&w, x, Some(&mut ranks), Some(&extra)).unwrap();
    assert_eq!(ranks.iter().filter(|&&v| v == 937).count(), 1);
    restricted.joint_scan = true;
    restricted.tree_topk = true;
    for (history, expected) in [(&[][..], sparse), (&extra[..], overlap)] {
        assert_eq!(restricted.live_mass(&w, x, Some(&mut ranks), Some(history)).unwrap(), expected);
        assert_eq!(ranks.iter().filter(|&&v| v == 937).count(), 1);
    }
    restricted.joint_scan = false;
    restricted.tree_topk = false;
    restricted.set_rows(K, false).unwrap();
    assert_eq!(restricted.rows(&[]), K);
    assert_eq!(restricted.live_mass(&w, x, None, Some(&extra)).unwrap(), overlap);
    assert!(!restricted.should_expand(&[937, 800], 0));
    let mut vocab = vec![""; 1024];
    vocab[800..804].copy_from_slice(&["<|im_start|>", "<|im_end|>", "<think>", "</think>"]);
    restricted.recent_window(&vocab);
    assert!(!restricted.should_expand(&[937, 800, 801, 802, 803], 0));
    let mut recent = vec![937, 937];
    recent.extend([1; 30]);
    assert!(restricted.should_expand(&recent, 31));
    recent.push(1);
    assert!(!restricted.should_expand(&recent, 32));
    restricted.set_rows(K, false).unwrap();
    assert!(!restricted.should_expand(&[937, 937], 0));
    assert!(!restricted.new_tiles(&[937, 938, 1, u64::MAX], 1, 8, 1));
    assert!(restricted.new_tiles(&[937, 800], 1, 8, 1));
    let mut window = vec![937];
    window.extend([1; 7]);
    assert!(restricted.new_tiles(&window, 0, 8, 1));
    window.push(938);
    assert!(!restricted.new_tiles(&window, 0, 8, 1));
    restricted.set_rows(K, true).unwrap();
    assert!(restricted.should_expand(&[1, 937, 800], 1));
    assert!(!restricted.should_expand(&[937, 800], 1));
    assert!(!restricted.should_expand(&[937, 938, 800], 1));
    assert!(!restricted.should_expand(&[937, 938, 1], 0));
    let mut expired = vec![937, 800];
    expired.extend([1; 15]);
    assert!(!restricted.should_expand(&expired, 0));
    assert_eq!(restricted.scan::<true, true, false>(&w, x, None, None).unwrap().0, 937);
    assert!(restricted.set_rows(1024, true).is_err());
    restricted.set_rows(1024, false).unwrap();
    assert!(restricted.history_tiles(&[937]).is_empty());
    let head = Shortlist::pack(&w).unwrap();
    for t in &head.tiles {
        assert_eq!(t.score::<true>(x, &bias(x)), t.reference(x));
        assert_eq!(t.score::<false>(x, &bias(x)), t.reference(x));
    }
    assert_eq!(head.propose(&w, x).unwrap(), 937);
    assert!(head.propose(&w, &x[1..]).is_err());
    assert!(head.propose(&w[1..], x).is_err());
    assert_eq!(head.take_stats(), [1, K, 0]);
    let (id, gap) = head.rank::<true>(&w, x).unwrap();
    assert_eq!(id, 937);
    assert!(gap > 0. && gap.is_finite());
    let (winner, delta, prob) = head.score::<true, true>(&w, x).unwrap();
    assert_eq!((winner, delta), (id, gap));
    assert_eq!(head.take_stats(), [2, 2 * K, 0]);
    let mut ranked = Vec::new();
    let result = head.scan::<true, true, false>(&w, x, Some(&mut ranked), Some(&[])).unwrap();
    assert_eq!(result, (winner, delta, prob));
    assert_eq!(ranked[0] as u64, winner);
    assert_eq!(ranked.len(), K);
    assert_eq!(head.take_stats(), [0; 3]);
    let mut probes = vec![usize::MAX; K];
    assert_eq!(head.live_mass(&w, x, Some(&mut probes), Some(&[])).unwrap(), result);
    assert_eq!(probes, ranked[..16]);
    assert_eq!(head.take_stats(), [1, K, 0]);
    assert!((1. / K as f32..=1.).contains(&prob));
    let zero = [Block {
        scale: [0; 2],
        values: [0; 32],
    }; B];
    assert_eq!(head.rank::<true>(&w, &zero).unwrap(), (0, 0.));
    assert_eq!(
        head.score::<true, true>(&w, &zero).unwrap(),
        (0, 0., 1. / K as f32)
    );
    assert_eq!(
        head.propose(
            &w,
            &[Block {
                scale: [0; 2],
                values: [0; 32]
            }; B]
        )
        .unwrap(),
        0
    );
}

#[test]
#[ignore = "requires QROX_Q8_OUTPUT, optional QROX_Q8_INPUTS"]
fn profile_real_proposals() {
    use crate::parallel::read_profile_blocks as read;
    let w = read(std::env::var_os("QROX_Q8_OUTPUT").unwrap());
    assert_eq!(w.len(), 248320 * B);
    let inputs = if let Some(path) = std::env::var_os("QROX_Q8_INPUTS") {
        read(path)
    } else {
        let mut seed = 42u32;
        (0..32 * B)
            .map(|_| Block {
                scale: 0x1800u16.to_le_bytes(),
                values: std::array::from_fn(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    (seed >> 24) as i8
                }),
            })
            .collect()
    };
    let n = inputs.len() / B;
    assert!(n > 0);
    let four = Proposal::pack(&w, false).unwrap();
    let two = Proposal::pack(&w, true).unwrap();
    let mut times = [vec![], vec![], vec![], vec![]];
    let mut hits = [0; 4];
    for (i, x) in inputs.chunks_exact(B).enumerate() {
        let mut ids = [0; 4];
        for j in 0..4 {
            let k = (i + j) % 4;
            let start = std::time::Instant::now();
            ids[k] = match k {
                0 => crate::parallel::greedy::<1>(&w, x).unwrap()[0],
                1 => four.propose(&w, x).unwrap(),
                2 => two.propose(&w, x).unwrap(),
                _ => match &two {
                    Proposal::Two(h) => h.scan::<false, false, true>(&w, x, None, Some(&[])).unwrap().0,
                    _ => unreachable!(),
                },
            };
            times[k].push(start.elapsed().as_micros());
        }
        assert_eq!(ids[2], ids[3]);
        for k in 0..4 {
            hits[k] += usize::from(ids[0] == ids[k]);
        }
    }
    let median = times.map(|mut t| {
        t.sort_unstable();
        t[n / 2]
    });
    println!(
        "proposal_rows={n} full_four_two_split_us={median:?} matches={hits:?} four_bytes={} two_bytes={} four_stats={:?} two_stats={:?}",
        four.bytes(),
        two.bytes(),
        four.take_stats(),
        two.take_stats()
    );
}

#[test]
#[ignore = "requires QROX_Q8_OUTPUT"]
fn profile_history_window() {
    profile_windows(false)
}

#[test]
#[ignore = "synthetic or QROX_Q8_OUTPUT"]
fn profile_sparse_window() {
    profile_windows(true)
}

#[cfg(test)]
fn profile_windows(sparse: bool) {
    use crate::parallel::read_profile_blocks as read;
    let w = match std::env::var_os("QROX_Q8_OUTPUT") {
        Some(path) => read(path),
        None if sparse || std::env::var_os("QROX_COMPARE_TREE_TOPK").is_some() => {
            let mut rng = 53u32;
            (0..248320 * B).map(|_| Block {
                scale: (0x1800u16 | ((rng >> 16) as u16 & 0x3ff)).to_le_bytes(),
                values: std::array::from_fn(|_| {
                    rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
                    (rng >> 24) as i8
                }),
            }).collect()
        }
        None => panic!("QROX_Q8_OUTPUT required"),
    };
    assert_eq!(w.len(), 248320 * B);
    let mut head = Shortlist::pack(&w).unwrap();
    if sparse {
        head.set_rows(8192, false).unwrap();
        let ids: Vec<_> = (0..10880).map(|i| 8192 + i * 21).collect();
        head.pack_sparse(&w, &ids);
    } else {
        head.set_rows(32768, false).unwrap();
        head.cluster = true;
    }
    let extra = head.history_tiles(&[96000, 97000, 98000, 180000]);
    if !sparse { assert_eq!(extra.len(), 513); }
    let tree = std::env::var_os("QROX_COMPARE_TREE_TOPK").is_some();
    let mut times = [Vec::new(), Vec::new()];
    for i in 0..260 {
        // Synthetic queries from strided weight rows, alternating AB and BA.
        let start = (i * 7919 % 248320) * B;
        let q = &w[start..start + B];
        let mut reference = None;
        for j in 0..2 {
            let mode = (i + j) % 2;
            head.joint_scan = tree || mode == 1;
            head.tree_topk = tree && mode == 1;
            let mut ranks = Vec::new();
            let now = std::time::Instant::now();
            let result = head.scan::<true, true, false>(&w, q, Some(&mut ranks), Some(&extra)).unwrap();
            if i >= 4 {
                times[mode].push(now.elapsed().as_micros());
            }
            assert_eq!(ranks.len(), K);
            if let Some(expected) = &reference {
                assert_eq!(expected, &(result, ranks));
            } else {
                reference = Some((result, ranks));
            }
        }
    }
    for (mode, mut values) in times.into_iter().enumerate() {
        values.sort_unstable();
        println!("{}={mode} p25_us={} p50_us={} p75_us={}", if tree { "tree" } else { "joint" }, values[64], values[128], values[192]);
    }
}

#[test]
fn japanese_draft_filters_byte_bpe_after_prefix() {
    // あ (in prefix), cat kanji, 漢字, パン, ASCII, 東京へ, partial あ.
    let vocab = ["ãģĤ", "çĮ«", "æ¼¢åŃĹ", "ãĥĳãĥ³", "abc", "æĿ±äº¬ãģ¸", "ãģ"];
    assert_eq!(japanese_ids(&vocab, 1), [1, 3, 5]);
    assert!(japanese_ids(&vocab, vocab.len()).is_empty());
}
