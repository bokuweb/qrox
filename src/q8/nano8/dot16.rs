//! One dword per output row. Finish each 32-value dot in integers before
//! scaling. This is exact for the integer dot, but changes FP summation order.
use super::*;

#[repr(C, align(32))]
pub(super) struct Tile {
    quants: [[u8; 64]; 8],
    scales: [u16; 16],
}
const _: () = assert!(core::mem::size_of::<Tile>() == 34 * 16);

pub(in crate::q8) unsafe fn pack(src: *const Block, dst: *mut u8, rows: usize, blocks: usize) {
    for p in 0..rows / 16 {
        for k in 0..blocks {
            let t = dst.cast::<Tile>().add(p * blocks + k);
            for r in 0..16 {
                let b = &*src.add((16 * p + r) * blocks + k);
                (*t).scales[r] = u16::from_le_bytes(b.scale);
                for g in 0..8 {
                    let a = b.values.as_ptr().add(g * 4).cast::<u32>().read_unaligned();
                    core::ptr::addr_of_mut!((*t).quants[g])
                        .cast::<u32>()
                        .add(r)
                        .write(a ^ 0x80808080);
                }
            }
        }
    }
}

pub(in crate::q8) trait Input {
    fn words(&self) -> *const i32;
    fn scale(&self) -> f32;
    unsafe fn correction(&self, bias: *const i32, i: usize) -> i32;
}
impl Input for Block {
    fn words(&self) -> *const i32 {
        self.values.as_ptr().cast()
    }
    fn scale(&self) -> f32 {
        self.factor()
    }
    unsafe fn correction(&self, bias: *const i32, i: usize) -> i32 {
        *bias.add(i)
    }
}
impl Input for DotInput {
    fn words(&self) -> *const i32 {
        self.values.as_ptr().cast()
    }
    fn scale(&self) -> f32 {
        self.scale
    }
    unsafe fn correction(&self, _: *const i32, _: usize) -> i32 {
        self.bias
    }
}

#[inline(always)]
unsafe fn tile<const C: usize, T: Input, const INTERLEAVE: bool>(
    w: *const Tile,
    x: *const T,
    bias: *const i32,
    y: *mut f32,
    stride: usize,
    blocks: usize,
) {
    let mut sums = [_mm512_setzero_ps(); C];
    accumulate::<C, T, INTERLEAVE, false, 0>(w, x, bias, &mut sums, blocks);
    for c in 0..C {
        _mm512_storeu_ps(y.add(c * stride), sums[c]);
    }
}

#[inline(always)]
unsafe fn accumulate<
    const C: usize,
    T: Input,
    const INTERLEAVE: bool,
    const ALIGNED: bool,
    const AHEAD: usize,
>(
    w: *const Tile,
    x: *const T,
    bias: *const i32,
    sums: &mut [__m512; C],
    blocks: usize,
) {
    let idx = |c: usize, k: usize| {
        if INTERLEAVE {
            k * C + c
        } else {
            c * blocks + k
        }
    };
    for k in 0..blocks {
        let t = w.add(k).cast::<u8>();
        if AHEAD != 0 && k + AHEAD < blocks {
            let next = w.add(k + AHEAD).cast::<i8>();
            for line in 0..8 {
                _mm_prefetch::<_MM_HINT_T0>(next.add(64 * line));
            }
        }
        // Experimental layout puts scales first on alternate half-lines.
        let offset = if ALIGNED { (t as usize) & 32 } else { 0 };
        let mut dot = [_mm512_setzero_si512(); C];
        for c in 0..C {
            dot[c] = _mm512_set1_epi32((*x.add(idx(c, k))).correction(bias, c * blocks + k));
        }
        for g in 0..8 {
            let v = _mm512_loadu_si512(t.add(offset + g * 64).cast());
            for c in 0..C {
                let b = &*x.add(idx(c, k));
                let q = b.words().add(g).read_unaligned();
                dot[c] = _mm512_dpbusd_epi32(dot[c], v, _mm512_set1_epi32(q));
            }
        }
        let scales = _mm512_cvtph_ps(_mm256_load_si256(t.add(512 - offset * 16).cast()));
        for c in 0..C {
            let d = _mm512_mul_ps(scales, _mm512_set1_ps((*x.add(idx(c, k))).scale()));
            sums[c] = _mm512_fmadd_ps(d, _mm512_cvtepi32_ps(dot[c]), sums[c]);
        }
    }
}

// Keep the two sets of accumulators separate so the original FMA order
// is unchanged. Revisit each stripe before streaming the next one.
#[cfg(test)]
unsafe fn striped<const TAIL: usize>(
    w: *const Tile,
    x: *const DotInput,
    y: *mut f32,
    stride: usize,
    blocks: usize,
    step: usize,
) {
    let mut a = [_mm512_setzero_ps(); 8];
    let mut b = [_mm512_setzero_ps(); TAIL];
    for k in (0..blocks).step_by(step) {
        let len = (blocks - k).min(step);
        accumulate::<8, DotInput, true, false, 0>(
            w.add(k),
            x.add(k * 8),
            core::ptr::null(),
            &mut a,
            len,
        );
        accumulate::<TAIL, DotInput, true, false, 0>(
            w.add(k),
            x.add(8 * blocks + k * TAIL),
            core::ptr::null(),
            &mut b,
            len,
        );
    }
    for c in 0..8 {
        _mm512_storeu_ps(y.add(c * stride), a[c]);
    }
    for c in 0..TAIL {
        _mm512_storeu_ps(y.add((8 + c) * stride), b[c]);
    }
}

pub(in crate::q8) unsafe fn project<T: Input>(
    w: *const u8,
    x: *const T,
    bias: *const i32,
    y: *mut f32,
    rows: usize,
    stride: usize,
    blocks: usize,
    cols: usize,
) {
    for p in 0..rows / 16 {
        let t = w.cast::<Tile>().add(p * blocks);
        let mut c = 0;
        macro_rules! run {
            ($n:literal) => {
                while cols - c >= $n {
                    tile::<$n, T, false>(
                        t,
                        x.add(c * blocks),
                        bias.wrapping_add(c * blocks),
                        y.add(16 * p + c * stride),
                        stride,
                        blocks,
                    );
                    c += $n;
                }
            };
        }
        // A ninth verification column can avoid a second pass. Keep
        // streaming output panels on the original path (EPYC 9V74).
        if bias.is_null()
            && rows <= 96
            && matches!(blocks, 24 | 96 | 384)
            && matches!(cols, 9 | 17 | 25)
        {
            tile::<9, T, false>(t, x, bias, y.add(16 * p), stride, blocks);
            c = 9;
        }
        run!(8);
        // A partially occupied batch still reads each weight only once.
        run!(7);
        run!(6);
        run!(5);
        run!(4);
        run!(3);
        run!(2);
        run!(1);
    }
}

#[test]
fn matches_integer_reference_with_tails() {
    extern crate std;
    use std::vec;
    use std::vec::Vec;
    const ROWS: usize = 32;
    const STRIDE: usize = 35;
    const COLS: usize = 256;
    #[repr(C, align(32))]
    #[derive(Clone)]
    struct Storage([u8; 544]);
    let block = |i: usize| Block {
        scale: [0x2001u16, 0xa020, 0x2804, 0x9400][i % 4].to_le_bytes(),
        values: core::array::from_fn(|j| match i % 11 {
            0 => -128,
            1 => 127,
            _ => (i * 71 + j * 19 + i * j) as i8,
        }),
    };
    for k in [24, 48, 96, 128, 384] {
        let w: Vec<_> = (0..ROWS * k).map(block).collect();
        let x: Vec<_> = (0..COLS * k).map(|i| block(i * 73 + 4)).collect();
        let mut storage = vec![Storage([0; 544]); ROWS / 16 * k];
        let packed = storage.as_mut_ptr().cast();
        let mut bias = vec![0; COLS * k];
        let mut ready = vec![DotInput::default(); COLS * k];
        let mut y = vec![-1.; COLS * STRIDE];
        unsafe {
            assert!(qrox_dot16_pack(w.as_ptr(), packed, ROWS, k));
            qrox_dot16_prepare(x.as_ptr(), ready.as_mut_ptr(), x.len());
            qrox_dot16_bias(x.as_ptr(), bias.as_mut_ptr(), x.len());
        }
        for cols in (1..=72).chain([80, 88, 96, 127, 142, 192, 255, COLS]) {
            y.fill(-1.);
            unsafe {
                assert!(qrox_dot16(
                    packed,
                    x.as_ptr(),
                    bias.as_ptr(),
                    y.as_mut_ptr(),
                    ROWS,
                    STRIDE,
                    k,
                    cols
                ));
            }
            let mut actual = vec![-1.; COLS * STRIDE];
            unsafe {
                assert!(qrox_dot16_ready(
                    packed,
                    ready.as_ptr(),
                    actual.as_mut_ptr(),
                    ROWS,
                    STRIDE,
                    k,
                    cols
                ));
            }
            if cols >= 2 {
                let mut z = vec![DotInput::default(); cols * k];
                assert!(actual
                    .iter()
                    .zip(&y)
                    .all(|(a, b)| a.to_bits() == b.to_bits()));
                actual.fill(-1.);
                unsafe {
                    for c in 0..cols {
                        for part in 0..5 {
                            let begin = k * part / 5;
                            let end = k * (part + 1) / 5;
                            let start = c / 8 * 8;
                            let width = (cols - start).min(8);
                            if width < 8 {
                                assert!(qrox_dot16_prepare_short(
                                    x.as_ptr().add(c * k + begin),
                                    z.as_mut_ptr().add(start * k + begin * width + c - start),
                                    end - begin,
                                    width,
                                ));
                                continue;
                            }
                            qrox_dot16_prepare8(
                                x.as_ptr().add(c * k + begin),
                                z.as_mut_ptr().add((c / 8 * k + begin) * 8 + c % 8),
                                end - begin,
                            );
                        }
                    }
                    assert!(qrox_dot16_panels8(
                        packed,
                        z.as_ptr(),
                        actual.as_mut_ptr(),
                        ROWS,
                        STRIDE,
                        k,
                        cols
                    ));
                }
            }
            assert!(actual
                .iter()
                .zip(&y)
                .all(|(a, b)| a.to_bits() == b.to_bits()));
            assert!(y[cols * STRIDE..].iter().all(|&v| v == -1.));
            for c in 0..cols {
                for r in 0..ROWS {
                    let mut acc = 0f32;
                    for i in 0..k {
                        let a = &w[r * k + i];
                        let b = &x[c * k + i];
                        let dot: i32 = a
                            .values
                            .iter()
                            .zip(b.values)
                            .map(|(&u, v)| u as i32 * v as i32)
                            .sum();
                        acc = (dot as f32).mul_add(a.factor() * b.factor(), acc);
                    }
                    assert_eq!(y[c * STRIDE + r].to_bits(), acc.to_bits());
                }
                assert_eq!(&y[c * STRIDE + ROWS..(c + 1) * STRIDE], &[-1.; 3]);
            }
        }
    }
}

pub(in crate::q8) unsafe fn ready_output(
    w: *const u8,
    x: *const DotInput,
    y: *mut f32,
    rows: usize,
    stride: usize,
    blocks: usize,
    cols: usize,
) {
    if cols == 1 && blocks == 96 && rows >= 1024 && crate::q8::qrox_dot16_default_input8() {
        for p in 0..rows / 16 {
            fused::<1, false>(
                w.cast::<Tile>().add(p * blocks),
                x,
                y.add(p * 16),
                stride,
                blocks,
            );
        }
    } else {
        project(w, x, core::ptr::null(), y, rows, stride, blocks, cols);
    }
}

// One weight stream for the last complete panel and its compact tail.
// Registers 0..14 hold float sums, 16..30 hold exact integer dots.
// Use memory broadcasts so even 15 columns fit without spilling.
#[inline(always)]
unsafe fn fused<const C: usize, const PACKED: bool>(
    w: *const Tile,
    x: *const DotInput,
    y: *mut f32,
    stride: usize,
    blocks: usize,
) {
    const _: () = {
        assert!(core::mem::offset_of!(DotInput, values) == 0);
        assert!(core::mem::offset_of!(DotInput, scale) == 32);
        assert!(core::mem::offset_of!(DotInput, bias) == 36);
    };
    debug_assert!(blocks > 0 && matches!(C, 1..=15));
    macro_rules! panel {
        ($(($s:literal,$d:literal,$base:literal)),+) => {
            core::arch::asm!(
                $(concat!(".if {cols} > ",$s,"\nvxorps zmm",$s,",zmm",$s,",zmm",$s,"\n.endif"),)+
                "2:",
                $(concat!(".if {cols} > ",$s,"\nvpbroadcastd zmm",$d,",dword ptr [",$base,"+{bias}]\n.endif"),)+
                ".irp g,0,1,2,3,4,5,6,7",
                r"prefetcht0 byte ptr [{w}+3264+64*\g]",
                r"vmovdqu64 zmm15,zmmword ptr [{w}+64*\g]",
                $(concat!(".if {cols} > ",$s,"\nvpdpbusd zmm",$d,",zmm15,dword ptr [",$base,"+4*\\g]{{1to16}}\n.endif"),)+
                ".endr",
                "vcvtph2ps zmm15,ymmword ptr [{w}+512]",
                $(concat!(".if {cols} > ",$s,
                    "\nvcvtdq2ps zmm",$d,",zmm",$d,
                    "\nvmulps zmm31,zmm15,dword ptr [",$base,"+{scale}]{{1to16}}",
                    "\nvfmadd231ps zmm",$s,",zmm31,zmm",$d,"\n.endif"),)+
                "add {w},544","add {x},{step}","add {tail},{inc}","dec {k}","jnz 2b",
                $(concat!(".if {cols} > ",$s,"\nvmovups zmmword ptr [{y}],zmm",$s,"\nadd {y},{stride}\n.endif"),)+
                w=inout(reg) w=>_, x=inout(reg) x=>_, tail=inout(reg) x.add(C.min(8)*blocks)=>_,
                y=inout(reg)y=>_, stride=in(reg)stride*4, k=inout(reg)blocks=>_,
                bias=const if PACKED {32} else {36}, scale=const if PACKED {36} else {32},
                step=const (if C<8 {C} else {8})*40, inc=const C.saturating_sub(8)*40, cols=const C,
                out("zmm0") _,out("zmm1") _,out("zmm2") _,out("zmm3") _,
                out("zmm4") _,out("zmm5") _,out("zmm6") _,out("zmm7") _,
                out("zmm8") _,out("zmm9") _,out("zmm10") _,out("zmm11") _,
                out("zmm12") _,out("zmm13") _,out("zmm14") _,out("zmm15") _,
                out("zmm16") _,out("zmm17") _,out("zmm18") _,out("zmm19") _,
                out("zmm20") _,out("zmm21") _,out("zmm22") _,out("zmm23") _,
                out("zmm24") _,out("zmm25") _,out("zmm26") _,out("zmm27") _,
                out("zmm28") _,out("zmm29") _,out("zmm30") _,out("zmm31") _,
                options(nostack))
        };
    }
    panel!(
        (0, 16, "{x}"),
        (1, 17, "{x}+40"),
        (2, 18, "{x}+80"),
        (3, 19, "{x}+120"),
        (4, 20, "{x}+160"),
        (5, 21, "{x}+200"),
        (6, 22, "{x}+240"),
        (7, 23, "{x}+280"),
        (8, 24, "{tail}"),
        (9, 25, "{tail}+40"),
        (10, 26, "{tail}+80"),
        (11, 27, "{tail}+120"),
        (12, 28, "{tail}+160"),
        (13, 29, "{tail}+200"),
        (14, 30, "{tail}+240")
    );
}

pub(in crate::q8) unsafe fn interleaved(
    w: *const u8,
    x: *const DotInput,
    y: *mut f32,
    rows: usize,
    stride: usize,
    blocks: usize,
    cols: usize,
) {
    if blocks == 96
        && ((matches!(cols, 5..=7) && rows >= 96)
            || (cols == 8 && rows >= 1024)
            || (9..=15).contains(&cols))
        && crate::q8::qrox_dot16_default_input8()
    {
        macro_rules! run {
            ($n:literal) => {{
                for p in 0..rows / 16 {
                    fused::<$n, false>(
                        w.cast::<Tile>().add(p * blocks),
                        x,
                        y.add(16 * p),
                        stride,
                        blocks,
                    );
                }
                return;
            }};
        }
        match cols {
            5 => run!(5),
            6 => run!(6),
            7 => run!(7),
            8 => run!(8),
            9 => run!(9),
            10 => run!(10),
            11 => run!(11),
            12 => run!(12),
            13 => run!(13),
            14 => run!(14),
            15 => run!(15),
            _ => {}
        }
    }
    for p in 0..rows / 16 {
        let full = cols / 8 * 8;
        let t = w.cast::<Tile>().add(p * blocks);
        for c in (0..full).step_by(8) {
            tile::<8, DotInput, true>(
                t,
                x.add(c * blocks),
                core::ptr::null(),
                y.add(16 * p + c * stride),
                stride,
                blocks,
            );
        }
        if full == cols {
            continue;
        }
        // The last panel is compact. No padding or extra scratch space.
        let tail = x.add(full * blocks);
        let dst = y.add(16 * p + full * stride);
        macro_rules! short {
            ($n:literal) => {
                tile::<$n, DotInput, true>(t, tail, core::ptr::null(), dst, stride, blocks)
            };
        }
        match cols - full {
            1 => short!(1),
            2 => short!(2),
            3 => short!(3),
            4 => short!(4),
            5 => short!(5),
            6 => short!(6),
            7 => short!(7),
            _ => return,
        }
    }
}

#[test]
#[ignore = "synthetic AVX-512 projection timing"]
fn profile_wide_panel() {
    extern crate std;
    use core::hint::black_box;
    use std::{println, time::Instant, vec, vec::Vec};

    fn compare<const C: usize, const TAIL: usize>(rows: usize, blocks: usize) {
        let block = |i: usize| Block {
            scale: (0x2200 + (i % 127) as u16).to_le_bytes(),
            values: core::array::from_fn(|j| (i * 71 + j * 19 + i * j) as i8),
        };
        let w: Vec<_> = (0..rows * blocks).map(block).collect();
        let x: Vec<_> = (0..C * blocks).map(block).collect();
        let mut tiles = Vec::<core::mem::MaybeUninit<Tile>>::with_capacity(w.len() / 16);
        let packed = tiles.as_mut_ptr().cast::<u8>();
        let mut ready = vec![DotInput::default(); x.len()];
        let mut panel = ready.clone();
        let mut split = ready.clone();
        assert_eq!(C, 8 + TAIL);
        unsafe {
            pack(w.as_ptr(), packed, rows, blocks);
            prepare_dot::<1>(x.as_ptr(), ready.as_mut_ptr(), x.len());
            for c in 0..C {
                if c < 8 {
                    prepare_dot::<8>(
                        x.as_ptr().add(c * blocks),
                        split.as_mut_ptr().add(c),
                        blocks,
                    );
                } else {
                    prepare_dot::<TAIL>(
                        x.as_ptr().add(c * blocks),
                        split.as_mut_ptr().add(8 * blocks + c - 8),
                        blocks,
                    );
                }
                prepare_dot::<C>(
                    x.as_ptr().add(c * blocks),
                    panel.as_mut_ptr().add(c),
                    blocks,
                );
            }
        }
        let mut outputs = core::array::from_fn::<_, 6, _>(|_| vec![0.; C * rows]);
        let mut times = core::array::from_fn::<_, 6, _>(|_| Vec::new());
        let reps = (32768 / (rows * blocks)).max(1);
        for i in 0..24 {
            for j in 0..6 {
                let variant = (i + j) % 6;
                let y = outputs[variant].as_mut_ptr();
                let start = Instant::now();
                for _ in 0..reps {
                    unsafe {
                        let w = black_box(packed);
                        if variant == 0 {
                            project(
                                w,
                                ready.as_ptr(),
                                core::ptr::null(),
                                y,
                                rows,
                                rows,
                                blocks,
                                C,
                            );
                        } else if variant == 5 {
                            interleaved(w, split.as_ptr(), y, rows, rows, blocks, C);
                        } else if variant >= 3 {
                            for p in 0..rows / 16 {
                                striped::<TAIL>(
                                    w.cast::<Tile>().add(p * blocks),
                                    split.as_ptr(),
                                    y.add(16 * p),
                                    rows,
                                    blocks,
                                    if variant == 3 { 16 } else { 32 },
                                );
                            }
                        } else if variant == 2 {
                            for p in 0..rows / 16 {
                                let weight = w.cast::<Tile>().add(p * blocks);
                                tile::<8, DotInput, true>(
                                    weight,
                                    split.as_ptr(),
                                    core::ptr::null(),
                                    y.add(16 * p),
                                    rows,
                                    blocks,
                                );
                                tile::<TAIL, DotInput, true>(
                                    weight,
                                    split.as_ptr().add(8 * blocks),
                                    core::ptr::null(),
                                    y.add(16 * p + 8 * rows),
                                    rows,
                                    blocks,
                                );
                            }
                        } else {
                            for p in 0..rows / 16 {
                                tile::<C, DotInput, true>(
                                    w.cast::<Tile>().add(p * blocks),
                                    panel.as_ptr(),
                                    core::ptr::null(),
                                    y.add(16 * p),
                                    rows,
                                    blocks,
                                );
                            }
                        }
                        black_box(&outputs[variant]);
                    }
                }
                if i >= 3 {
                    times[variant].push(start.elapsed().as_secs_f64() * 1e6 / reps as f64);
                }
            }
            for output in &outputs[1..] {
                assert!(outputs[0]
                    .iter()
                    .zip(output)
                    .all(|(a, b)| a.to_bits() == b.to_bits()));
            }
        }
        let [old, new, split, k16, k32, dispatch] = times.map(|mut t| {
            t.sort_unstable_by(f64::total_cmp);
            t[t.len() / 2]
        });
        println!("wide rows={rows} blocks={blocks} cols={C} dispatch_gain={:.3} dispatch_us={dispatch:.2} prepared_us={old:.3} panel_us={new:.3} split_us={split:.3} speedup={:.3} split={:.3} k16_gain={:.3} k32_gain={:.3}",split/dispatch,old/new,old/split,split/k16,split/k32);
    }
    for (rows, k) in [(96, 24), (96, 96), (96, 384), (8192, 96), (32768, 96)] {
        compare::<9, 1>(rows, k);
        compare::<10, 2>(rows, k);
        compare::<11, 3>(rows, k);
        compare::<12, 4>(rows, k);
        compare::<13, 5>(rows, k);
        compare::<14, 6>(rows, k);
        compare::<15, 7>(rows, k);
        compare::<16, 8>(rows, k);
    }
}

#[test]
#[ignore = "four-worker AVX-512 DOT16 streaming benchmark"]
fn profile_alignment() {
    extern crate std;
    use core::hint::black_box;
    use std::{println, sync::Barrier, thread, time::Instant, vec, vec::Vec};

    unsafe fn project<const C: usize, const ALIGNED: bool, const AHEAD: usize>(
        w: &[Tile],
        x: &[DotInput],
        out: &mut [f32],
        blocks: usize,
    ) {
        let rows = w.len() / blocks * 16;
        for (p, panel) in w.chunks_exact(blocks).enumerate() {
            let mut sums = [_mm512_setzero_ps(); C];
            accumulate::<C, DotInput, true, ALIGNED, AHEAD>(
                panel.as_ptr(),
                x.as_ptr(),
                core::ptr::null(),
                &mut sums,
                blocks,
            );
            for c in 0..C {
                _mm512_storeu_ps(out.as_mut_ptr().add(c * rows + p * 16), sums[c]);
            }
        }
    }

    fn compare<const C: usize>(rows: usize, blocks: usize) {
        let n = rows / 16 * blocks;
        let copies = (48 * 1024 * 1024 / (544 * n)).max(2);
        let sync = Barrier::new(4);
        thread::scope(|scope| {
            for worker in 0..4 {
                let sync = &sync;
                scope.spawn(move || {
                    let block = |i: usize| Block {
                        scale: (0x2200 + (i % 127) as u16).to_le_bytes(),
                        values: core::array::from_fn(|j| (i * 71 + j * 19 + i * j + worker) as i8),
                    };
                    let x: Vec<_> = (0..C * blocks).map(block).collect();
                    let mut ready = vec![DotInput::default(); x.len()];
                    let mut tiles = Vec::new();
                    tiles.resize_with(n*copies,|| Tile{quants:[[0;64];8],scales:[0;16]});
                    let mut aligned = Vec::new();
                    aligned.resize_with(n*copies,|| Tile{quants:[[0;64];8],scales:[0;16]});
                    let weights: Vec<_> = (0..rows*blocks).map(block).collect();
                    unsafe {
                        for c in 0..C {
                            prepare_dot::<C>(x.as_ptr().add(c*blocks),ready.as_mut_ptr().add(c),blocks);
                        }
                        for slab in tiles.chunks_exact_mut(n) {
                            pack(weights.as_ptr(),slab.as_mut_ptr().cast(),rows,blocks);
                        }
                        for (src,dst) in tiles.iter().zip(&mut aligned) {
                            let src = core::ptr::from_ref(src).cast::<u8>();
                            let dst = core::ptr::from_mut(dst).cast::<u8>();
                            let offset = (dst as usize) & 32;
                            core::ptr::copy_nonoverlapping(src,dst.add(offset),512);
                            core::ptr::copy_nonoverlapping(src.add(512),dst.add(512 - offset*16),32);
                        }
                    }
                    let mut out: [_;5] = core::array::from_fn(|_| vec![0.;rows*C]);
                    let mut times = [[0.;20];5];
                    let mut exact = true;
                    for trial in 0..25 {
                        for step in 0..5 {
                            let m = (step+trial)%5;
                            let w = if m==1 { &aligned } else { &tiles };
                            sync.wait();
                            let start = Instant::now();
                            for slab in w.chunks_exact(n) {
                                unsafe {
                                    match m {
                                        0 => project::<C,false,0>(slab,&ready,&mut out[m],blocks),
                                        1 => project::<C,true,0>(slab,&ready,&mut out[m],blocks),
                                        2 => project::<C,false,4>(slab,&ready,&mut out[m],blocks),
                                        3 => project::<C,false,8>(slab,&ready,&mut out[m],blocks),
                                        _ => project::<C,false,16>(slab,&ready,&mut out[m],blocks),
                                    }
                                }
                                black_box(&out[m]);
                            }
                            sync.wait();
                            if trial>=5 { times[m][trial-5] = start.elapsed().as_secs_f64()*1e3; }
                        }
                        exact &= out[1..].iter().all(|v| out[0].iter().zip(v).all(|(a,b)| a.to_bits()==b.to_bits()));
                    }
                    assert!(exact);
                    if worker==0 {
                        let [a,b,c,d,e] = times.map(|mut t| {t.sort_unstable_by(f64::total_cmp);(t[9]+t[10])/2.});
                        println!("alignment rows={rows} blocks={blocks} cols={C} copies={copies} current_ms={a:.3} aligned_ms={b:.3} gain={:.3} pf4={:.3} pf8={:.3} pf16={:.3}",a/b,a/c,a/d,a/e);
                    }
                });
            }
        });
    }
    for (rows, blocks) in [(96, 96), (96, 384), (8192, 96)] {
        compare::<1>(rows, blocks);
        compare::<8>(rows, blocks);
    }
}

#[test]
fn streaming_output_with_padded_stride() {
    extern crate std;
    use std::{vec, vec::Vec};
    const ROWS: usize = 1024;
    const STRIDE: usize = ROWS + 3;
    const K: usize = 96;
    let block = |i: usize| Block {
        scale: (0x2400 + (i % 127) as u16).to_le_bytes(),
        values: core::array::from_fn(|j| (i * 71 + j * 19 + i * j) as i8),
    };
    let w: Vec<_> = (0..ROWS * K).map(block).collect();
    let x: Vec<_> = (0..8 * K).map(|i| block(i * 17 + 3)).collect();
    let mut tiles = Vec::new();
    tiles.resize_with(ROWS * K / 16, || Tile {
        quants: [[0; 64]; 8],
        scales: [0; 16],
    });
    let packed = tiles.as_mut_ptr().cast::<u8>();
    let mut z = vec![DotInput::default(); 8 * K];
    let mut expected = vec![-1.; STRIDE * 8];
    let mut actual = expected.clone();
    unsafe {
        pack(w.as_ptr(), packed, ROWS, K);
        for c in 0..8 {
            prepare_dot::<8>(x.as_ptr().add(c * K), z.as_mut_ptr().add(c), K);
        }
        for p in 0..ROWS / 16 {
            tile::<8, DotInput, true>(
                tiles.as_ptr().add(p * K),
                z.as_ptr(),
                core::ptr::null(),
                expected.as_mut_ptr().add(p * 16),
                STRIDE,
                K,
            );
        }
        interleaved(packed, z.as_ptr(), actual.as_mut_ptr(), ROWS, STRIDE, K, 8);
        assert!(expected
            .iter()
            .zip(&actual)
            .all(|(a, b)| a.to_bits() == b.to_bits()));
        for cols in 2..8 {
            actual.fill(-1.);
            for c in 0..cols {
                assert!(crate::q8::qrox_dot16_prepare_short(
                    x.as_ptr().add(c * K),
                    z.as_mut_ptr().add(c),
                    K,
                    cols,
                ));
            }
            interleaved(
                packed,
                z.as_ptr(),
                actual.as_mut_ptr(),
                ROWS,
                STRIDE,
                K,
                cols,
            );
            assert!(expected[..cols * STRIDE]
                .iter()
                .zip(&actual)
                .all(|(a, b)| a.to_bits() == b.to_bits()));
            assert!(actual[cols * STRIDE..].iter().all(|&a| a == -1.));
        }
        actual.fill(-1.);
        prepare_dot::<1>(x.as_ptr(), z.as_mut_ptr(), K);
        ready_output(packed, z.as_ptr(), actual.as_mut_ptr(), ROWS, STRIDE, K, 1);
        assert!(expected[..STRIDE]
            .iter()
            .zip(&actual)
            .all(|(a, b)| a.to_bits() == b.to_bits()));
        assert!(actual[STRIDE..].iter().all(|&a| a == -1.));
    }
}

#[test]
#[ignore = "four-worker AVX-512 DOT16 streaming benchmark"]
fn profile_short_stream() {
    extern crate std;
    use core::hint::black_box;
    use std::{println, sync::Barrier, thread, time::Instant, vec, vec::Vec};

    fn compare<const C: usize>(rows: usize, blocks: usize) {
        let n = rows / 16 * blocks;
        let copies = (48 * 1024 * 1024 / (544 * n)).max(2);
        let sync = Barrier::new(4);
        thread::scope(|scope| {
            for worker in 0..4 {
                let sync = &sync;
                scope.spawn(move || {
                    let block = |i: usize| Block {
                        scale: (0x2200 + (i % 127) as u16).to_le_bytes(),
                        values: core::array::from_fn(|j| (i * 71 + j * 19 + i * j + worker) as i8),
                    };
                    let x: Vec<_> = (0..C * blocks).map(block).collect();
                    let mut ready = vec![DotInput::default(); x.len()];
                    let mut tiles = Vec::new();
                    tiles.resize_with(n*copies,|| Tile{quants:[[0;64];8],scales:[0;16]});
                    let mut linear = vec![DotInput::default(); x.len()];
                    let weights: Vec<_> = (0..rows*blocks).map(block).collect();
                    unsafe {
                        for c in 0..C {
                            prepare_dot::<C>(x.as_ptr().add(c*blocks),ready.as_mut_ptr().add(c),blocks);
                        }
                        for slab in tiles.chunks_exact_mut(n) {
                            pack(weights.as_ptr(),slab.as_mut_ptr().cast(),rows,blocks);
                        }
                        prepare_dot::<1>(x.as_ptr(),linear.as_mut_ptr(),x.len());
                    }
                    let stride = rows+13;
                    let mut out: [_;4] = core::array::from_fn(|_| vec![123.;stride*C]);
                    let mut times = [[0.;16];4];
                    let mut exact=true;
                    // Balance position and preceding mode. Modes 0 and 3 are identical controls.
                    for trial in 0..20 {
                        for m in [[0,1,3,2],[1,2,0,3],[2,3,1,0],[3,0,2,1]][trial%4] {
                            sync.wait();
                            let start=Instant::now();
                            for slab in tiles.chunks_exact(n) {
                                unsafe {
                                    let y=out[m].as_mut_ptr();
                                    if m==0 || m==3 {
                                        ready_output(slab.as_ptr().cast(),linear.as_ptr(),y,rows,stride,blocks,C);
                                    } else {
                                        for (i,panel) in slab.chunks_exact(blocks).enumerate() {
                                            if m==1 {
                                                tile::<C,DotInput,true>(panel.as_ptr(),ready.as_ptr(),core::ptr::null(),y.add(i*16),stride,blocks);
                                            } else {
                                                fused::<C, false>(panel.as_ptr(),ready.as_ptr(),y.add(i*16),stride,blocks);
                                            }
                                        }
                                    }
                                }
                                black_box(&out[m]);
                            }
                            sync.wait();
                            if trial>=4 { times[m][trial-4]=start.elapsed().as_secs_f64()*1e3; }
                        }
                        exact &= out[0].chunks_exact(stride).all(|col|col[..rows].iter().all(|a|a.is_finite()) && col[rows..].iter().all(|a|*a==123.)) && out[1..].iter().all(|v|out[0].iter().zip(v).all(|(a,b)|a.to_bits()==b.to_bits()));
                    }
                    assert!(exact);
                    if worker==0 {
                        let [a,b,c,d]=times.map(|mut t| {t.sort_unstable_by(f64::total_cmp);(t[7]+t[8])/2.});
                        println!("short_stream rows={rows} cols={C} base_ms={a:.3} packed={:.3} asm={:.3} control={:.3}",a/b,a/c,a/d);
                    }
                });
            }
        });
    }
    for rows in [96, 288, 8192] {
        compare::<2>(rows, 96);
        compare::<3>(rows, 96);
        compare::<4>(rows, 96);
        compare::<5>(rows, 96);
        compare::<6>(rows, 96);
        compare::<7>(rows, 96);
    }
}

// ggml's dense Input has the same 40-byte pitch as DotInput but stores
// the correction before the scale. Only the assembly reads those fields.
pub(in crate::q8) unsafe fn packed_batch(
    w: *const u8,
    x: *const DotInput,
    y: *mut f32,
    tiles: usize,
    stride: usize,
    blocks: usize,
    cols: usize,
) {
    macro_rules! project {
        ($n:literal) => {
            for t in 0..tiles {
                let tile = w.cast::<Tile>().add(t * blocks);
                fused::<$n, true>(tile, x, y.add(t * 16), stride, blocks);
            }
        };
    }
    match cols {
        2 => project!(2),
        3 => project!(3),
        4 => project!(4),
        5 => project!(5),
        6 => project!(6),
        7 => project!(7),
        8 => project!(8),
        _ => unreachable!(),
    }
}
