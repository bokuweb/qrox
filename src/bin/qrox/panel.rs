//! Q8_0 projections shared by GDN, QSA and shared experts.
#[derive(Default)]
pub(super) struct Projection<const B: usize> {
    pub(super) enabled: bool,
    pub(super) panels: Vec<qrox::q8::Panel16<B>>,
}

impl<const B: usize> Projection<B> {
    pub(super) fn configure(&mut self, enabled: bool, blocks: &[qrox::q8::Block]) -> usize {
        self.configure_pair(enabled, blocks, &[])
    }
    pub(super) fn configure_pair(
        &mut self,
        enabled: bool,
        blocks: &[qrox::q8::Block],
        second: &[qrox::q8::Block],
    ) -> usize {
        use rayon::prelude::*;
        self.enabled = enabled;
        if !enabled || !self.panels.is_empty() {
            return 0;
        }
        assert_eq!(blocks.len() % (16 * B), 0);
        assert_eq!(second.len() % (16 * B), 0);
        self.panels = blocks
            .par_chunks_exact(16 * B)
            .chain(second.par_chunks_exact(16 * B))
            .map(qrox::q8::Panel16::pack)
            .collect();
        std::mem::size_of_val(self.panels.as_slice())
    }
    // Keep the six-column rollback journal but only score the two live positions.
    pub(super) fn project2<const FULL: bool, const LANES: bool>(
        &self,
        x: &[qrox::q8::Block],
        y: &mut [[f32; 6]],
    ) {
        use rayon::prelude::*;
        assert!(x.len() >= 2 * B);
        let packed =
            std::array::from_fn(|i| std::array::from_fn(|j| qrox::q8::Single::pack(&x[j * B + i])));
        let (dst, tail) = y.as_chunks_mut::<16>();
        assert!(tail.is_empty());
        assert_eq!(dst.len(), self.panels.len());
        let score = |(rows, panel): (&mut [[f32; 6]; 16], &qrox::q8::Panel16<B>)| {
            let mut pair = [[0.; 2]; 16];
            if LANES {
                panel.score2_lane(&packed, &mut pair);
            } else if FULL {
                panel.score2_full(&packed, &mut pair);
            } else {
                panel.score2(&packed, &mut pair);
            }
            for (row, values) in rows.iter_mut().zip(pair) {
                row[..2].copy_from_slice(&values);
            }
        };
        if crate::parallel::active() {
            dst.par_iter_mut()
                .zip_eq(&self.panels)
                .with_min_len(256 / B)
                .for_each(score);
        } else {
            dst.iter_mut().zip(&self.panels).for_each(score);
        }
    }

    pub(super) fn project_prefix(&self, x: &[qrox::q8::Block], y: &mut [[f32; 6]], live: usize) {
        match live {
            3 => self.project_short::<3>(x, y),
            4 => self.project_short::<4>(x, y),
            5 => self.project_short::<5>(x, y),
            _ => unreachable!(),
        }
    }

    fn project_short<const N: usize>(&self, x: &[qrox::q8::Block], y: &mut [[f32; 6]]) {
        use rayon::prelude::*;
        let packed: [[_; N]; B] =
            std::array::from_fn(|i| std::array::from_fn(|j| qrox::q8::Single::pack(&x[j * B + i])));
        let (dst, tail) = y.as_chunks_mut::<16>();
        assert!(tail.is_empty());
        assert_eq!(dst.len(), self.panels.len());
        let score = |(rows, panel): (&mut [[f32; 6]; 16], &qrox::q8::Panel16<B>)| {
            let mut active = [[0.; N]; 16];
            panel.score_prefix(&packed, &mut active);
            for (row, src) in rows.iter_mut().zip(active) {
                row[..N].copy_from_slice(&src);
            }
        };
        if crate::parallel::active() {
            dst.par_iter_mut().zip_eq(&self.panels).with_min_len(256 / B).for_each(score);
        } else {
            dst.iter_mut().zip(&self.panels).for_each(score);
        }
    }

    // Shared experts have no six-column rollback journal. Store the
    // live lanes directly in gate/up and down buffers, without padding.
    pub(super) fn project_shared<const N: usize>(
        &self, x: &[qrox::q8::Block], y: &mut [[f32; N]],
    ) {
        use rayon::prelude::*;
        assert_eq!(x.len(), B * N);
        if N == 6 {
            return self.project6::<2>(x, y.as_flattened_mut().as_chunks_mut::<6>().0);
        }
        assert!((2..=5).contains(&N));
        let packed: [[_; N]; B] =
            std::array::from_fn(|i| std::array::from_fn(|j| qrox::q8::Single::pack(&x[j * B + i])));
        let (dst, tail) = y.as_chunks_mut::<16>();
        assert!(tail.is_empty());
        assert_eq!(dst.len(), self.panels.len());
        let score = |(rows, panel): (&mut [[f32; N]; 16], &qrox::q8::Panel16<B>)| {
            panel.score_prefix(&packed, rows);
        };
        if crate::parallel::active() {
            dst.par_iter_mut().zip_eq(&self.panels).with_min_len(256 / B).for_each(score);
        } else {
            dst.iter_mut().zip(&self.panels).for_each(score);
        }
    }

    pub(super) fn project6<const P: usize>(&self, x: &[qrox::q8::Block], y: &mut [[f32; 6]]) {
        Self::project6_rows::<P>(&self.panels, x, y)
    }
    pub(super) fn project6_aligned<const P: usize>(
        &self,
        x: &[qrox::q8::Block],
        y: &mut [[f32; 6]],
    ) {
        use rayon::prelude::*;
        let packed = qrox::q8::AlignedSix::<B>::pack(x);
        let (dst, tail) = y.as_chunks_mut::<16>();
        assert!(tail.is_empty());
        assert_eq!(dst.len(), self.panels.len());
        if crate::parallel::active() {
            dst.par_iter_mut()
                .zip_eq(&self.panels)
                .with_min_len(256 / B)
                .for_each(|(o, w)| w.score6_aligned::<P>(&packed, o));
        } else {
            for (o, w) in dst.iter_mut().zip(&self.panels) {
                w.score6_aligned::<P>(&packed, o);
            }
        }
    }
    fn project6_rows<const P: usize>(
        panels: &[qrox::q8::Panel16<B>],
        x: &[qrox::q8::Block],
        y: &mut [[f32; 6]],
    ) {
        use rayon::prelude::*;
        assert_eq!(x.len(), 6 * B);
        let packed =
            std::array::from_fn(|i| std::array::from_fn(|j| qrox::q8::Single::pack(&x[j * B + i])));
        let (dst, tail) = y.as_chunks_mut::<16>();
        assert!(tail.is_empty());
        assert_eq!(dst.len(), panels.len());
        if crate::parallel::active() {
            dst.par_iter_mut()
                .zip_eq(panels)
                .with_min_len(256 / B)
                .for_each(|(o, w)| w.score6::<P>(&packed, o));
        } else {
            for (o, w) in dst.iter_mut().zip(panels) {
                w.score6::<P>(&packed, o);
            }
        }
    }
    pub(super) fn project(&self, x: &[qrox::q8::Block], y: &mut [f32]) {
        Self::project_rows(&self.panels, x, y)
    }
    fn project_rows(panels: &[qrox::q8::Panel16<B>], x: &[qrox::q8::Block], y: &mut [f32]) {
        use rayon::prelude::*;
        assert_eq!(x.len(), B);
        let packed = std::array::from_fn(|i| qrox::q8::Single::pack(&x[i]));
        let (dst, tail) = y.as_chunks_mut::<16>();
        assert!(tail.is_empty());
        assert_eq!(dst.len(), panels.len());
        if crate::parallel::active() {
            dst.par_iter_mut()
                .zip_eq(panels)
                .with_min_len(512 / B)
                .for_each(|(o, w)| w.score(&packed, o));
        } else {
            for (o, w) in dst.iter_mut().zip(panels) {
                w.score(&packed, o);
            }
        }
    }

    // QSA stores Q, K and V consecutively. The last unscored layer needs
    // only the K,V suffix, starting on a full panel boundary.
    pub(super) fn apply<const N: usize>(&self, x: &[f32], first: usize) -> Vec<[f32; N]> {
        assert!(self.enabled && (N == 1 || N == 6));
        assert_eq!(first % 16, 0);
        assert_eq!(x.len(), B * 32 * N);
        let panels = &self.panels[first / 16..];
        let mut y = vec![[0.; N]; panels.len() * 16];
        let inputs: Vec<_> = x
            .as_chunks::<32>()
            .0
            .iter()
            .map(super::shared::quant)
            .collect();
        let dst = y.as_flattened_mut();
        if N == 6 {
            Self::project6_rows::<2>(panels, &inputs, dst.as_chunks_mut::<6>().0);
        } else {
            Self::project_rows(panels, &inputs, dst);
        }
        y
    }
}

#[test]
fn panel_pair_matches_raw_prefix() {
    use qrox::q8::Block;
    fn check<const B: usize>() {
        let make = |i: usize| Block {
            scale: (0x3200 + (i % 211) as u16).to_le_bytes(),
            values: std::array::from_fn(|j| (i * 73 + j * 31) as i8),
        };
        let w: Vec<_> = (0..32 * B).map(make).collect();
        let x: Vec<_> = (17..17 + 6 * B).map(make).collect();
        let mut panel = Projection::<B>::default();
        panel.configure(true, &w);
        let mut expected = [[-7.; 6]; 32];
        assert!(qrox::q8::matvec_prefix::<2, 6>(
            &w,
            &x[..2 * B],
            &mut expected
        ));
        let mut actual = [[-7.; 6]; 32];
        panel.project2::<false, false>(&x, &mut actual);
        for (a, b) in actual.iter().zip(expected) {
            assert_eq!(a.map(f32::to_bits), b.map(f32::to_bits));
        }
        actual.fill([-7.; 6]);
        panel.project2::<true, false>(&x, &mut actual);
        for (a, b) in actual.iter().zip(expected) {
            assert_eq!(a.map(f32::to_bits), b.map(f32::to_bits));
        }
        actual.fill([-7.; 6]);
        panel.project2::<true, true>(&x, &mut actual);
        for (a, b) in actual.iter().zip(expected) {
            assert_eq!(a.map(f32::to_bits), b.map(f32::to_bits));
        }
    }
    check::<64>();
    check::<128>();
}

// QKVZ and output favor different row counts on EPYC. Keep the same task
// boundaries as raw Q8 projection and prepare the two inputs once per layer.
pub(super) fn shifted_pair(
    w: &[qrox::q8::packed::Shift16],
    x: &[qrox::q8::Block],
    y: &mut [[f32; 6]],
    input: bool,
) {
    use qrox::q8::packed::{dual, shifted_rows};
    use rayon::prelude::*;
    let width = if input { 64 } else { 128 };
    let groups = width / 16;
    assert_eq!(w.len(), y.len() * groups);
    assert_eq!(y.len() % 4, 0);
    let p: Vec<_> = dual(&x[..2 * width]).collect();
    let run = |(tile, dst): (&[_], &mut [[f32; 6]])| {
        if input {
            shifted_rows::<1>(tile, &p, dst);
        } else {
            shifted_rows::<4>(tile, &p, dst);
        }
    };
    if crate::parallel::active() {
        let tasks = rayon::current_num_threads() * crate::parallel::Q8_TASKS.get();
        let chunk = y.len().div_ceil(tasks).next_multiple_of(8);
        w.par_chunks(chunk * groups).zip_eq(y.par_chunks_mut(chunk)).for_each(run);
    } else {
        run((w, y));
    }
}

#[test]
fn shifted_pair_matches_raw_across_workers() {
    use qrox::q8::{packed::Shift16, Block};
    let mut seed = 0xc02d_1685u32;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed
    };
    let mut block = || Block {
        scale: (0x2400 | (next() as u16 & 0x83ff)).to_le_bytes(),
        values: std::array::from_fn(|_| next() as i8),
    };
    let pool = rayon::ThreadPoolBuilder::new().num_threads(3).build().unwrap();
    for width in [64, 128] {
        // Distinct rows and a short final tile catch mistakes in the parallel split.
        let w: Vec<_> = (0..84 * width).map(|_| block()).collect();
        let x: Vec<_> = (0..6 * width).map(|_| block()).collect();
        let packed: Vec<_> = w.chunks_exact(16).map(Shift16::pack).collect();
        let mut expected = [[17.; 6]; 84];
        assert!(qrox::q8::matvec_prefix::<2, 6>(&w, &x[..2 * width], &mut expected));
        let check = || {
            let mut actual = [[17.; 6]; 84];
            shifted_pair(&packed, &x, &mut actual, width == 64);
            for (a, b) in actual.iter().zip(expected.iter()) {
                assert_eq!(a.map(f32::to_bits), b.map(f32::to_bits));
            }
        };
        check();
        pool.install(check);
    }
}
