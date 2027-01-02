//! Q8_0 matrix-vector product directly on little-endian GGUF blocks.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Block {
    pub scale: [u8; 2],
    pub values: [i8; 32],
}
const _: () = assert!(core::mem::size_of::<Block>() == 34);

#[inline(always)]
#[allow(dead_code)]
fn scale(b: &Block) -> f32 {
    half(b.scale)
}

#[inline(always)]
pub fn half(bytes: [u8; 2]) -> f32 {
    let h = u16::from_le_bytes(bytes) as u32;
    let sign = (h & 0x8000) << 16;
    let mag = h & 0x7fff;
    let bits = if mag < 1024 {
        ((mag as f32) * (1.0 / 16777216.0)).to_bits()
    } else if mag >= 0x7c00 {
        (mag << 13) + (224 << 23)
    } else {
        (mag << 13) + (112 << 23)
    };
    f32::from_bits(sign | bits)
}

#[inline(always)]
#[allow(dead_code)]
fn scalar(a: &Block, b: &Block) -> i32 {
    a.values
        .iter()
        .zip(&b.values)
        .map(|(&x, &y)| x as i32 * y as i32)
        .sum()
}

#[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
#[inline(always)]
fn partial_bytes(a: &[i8; 32], b: &[i8; 32]) -> core::arch::aarch64::int32x4_t {
    use core::arch::aarch64::*;
    // Both halves contain exactly 16 signed bytes.
    unsafe {
        let x = a.as_ptr();
        let y = b.as_ptr();
        let mut s = vdupq_n_s32(0);
        core::arch::asm!(
            "sdot {s:v}.4s, {a:v}.16b, {b:v}.16b",
            "sdot {s:v}.4s, {c:v}.16b, {d:v}.16b",
            s=inout(vreg) s, a=in(vreg) vld1q_s8(x), b=in(vreg) vld1q_s8(y),
            c=in(vreg) vld1q_s8(x.add(16)), d=in(vreg) vld1q_s8(y.add(16)),
            options(pure,nomem,nostack));
        s
    }
}

/// One activation block shared by every row of a decode projection.
#[repr(C)]
pub struct Single {
    values: [i8; 32],
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512vl",
        target_feature = "f16c",
        target_feature = "fma"
    ))]
    correction: [i32; 8],
    scale: f32,
}
impl Single {
    pub fn pack(x: &Block) -> Self {
        Self {
            values: x.values,
            #[cfg(all(
                target_arch = "x86_64",
                target_feature = "avx512vnni",
                target_feature = "avx512vl",
                target_feature = "f16c",
                target_feature = "fma"
            ))]
            correction: lane_correction(&x.values),
            scale: scale(x),
        }
    }
}
#[cfg(any(test, target_arch = "x86_64"))]
#[allow(dead_code)]
fn lane_correction(x: &[i8; 32]) -> [i32; 8] {
    core::array::from_fn(|i| -128 * x[4 * i..4 * i + 4].iter().map(|&v| v as i32).sum::<i32>())
}
pub(crate) trait Activation {
    fn bytes(&self) -> &[i8; 32];
    fn factor(&self) -> f32;
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512vl",
        target_feature = "f16c",
        target_feature = "fma"
    ))]
    fn bias(&self, xv: core::arch::x86_64::__m256i) -> core::arch::x86_64::__m256i;
}
impl Activation for Single {
    #[inline(always)]
    fn bytes(&self) -> &[i8; 32] {
        &self.values
    }
    #[inline(always)]
    fn factor(&self) -> f32 {
        self.scale
    }
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512vl",
        target_feature = "f16c",
        target_feature = "fma"
    ))]
    #[inline(always)]
    fn bias(&self, _: core::arch::x86_64::__m256i) -> core::arch::x86_64::__m256i {
        // Eight signed correction lanes correspond to the eight VNNI groups.
        unsafe { core::arch::x86_64::_mm256_loadu_si256(self.correction.as_ptr().cast()) }
    }
}
impl Activation for Block {
    #[inline(always)]
    fn bytes(&self) -> &[i8; 32] {
        &self.values
    }
    #[inline(always)]
    fn factor(&self) -> f32 {
        #[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
        return native_scale(self);
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512vnni",
            target_feature = "avx512vl",
            target_feature = "f16c",
            target_feature = "fma"
        ))]
        {
            use core::arch::x86_64::*;
            return unsafe {
                _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(
                    u16::from_le_bytes(self.scale) as i32,
                )))
            };
        }
        #[allow(unreachable_code)]
        scale(self)
    }
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512vl",
        target_feature = "f16c",
        target_feature = "fma"
    ))]
    #[inline(always)]
    fn bias(&self, xv: core::arch::x86_64::__m256i) -> core::arch::x86_64::__m256i {
        use core::arch::x86_64::*;
        unsafe {
            _mm256_sub_epi32(
                _mm256_setzero_si256(),
                _mm256_dpbusd_epi32(_mm256_setzero_si256(), _mm256_set1_epi8(-128), xv),
            )
        }
    }
}

#[inline(always)]
fn rows<const N: usize>(matrix: &[Block], input: &[impl Activation], out: &mut [f32]) {
    rows_impl::<N, _, false, false>(matrix, input, out, &[])
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512vnni",
    target_feature = "avx512vl",
    target_feature = "f16c",
    target_feature = "fma"
))]
#[inline(always)]
fn rows_impl<const N: usize, A: Activation, const CACHE: bool, const MTP: bool>(
    matrix: &[Block],
    input: &[A],
    out: &mut [f32],
    scales: &[f32],
) {
    rows_vnni::<N, A, CACHE, MTP>(matrix, input, out, scales, None)
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512vnni",
    target_feature = "avx512vl",
    target_feature = "f16c",
    target_feature = "fma"
))]
#[inline(always)]
fn rows_vnni<const N: usize, A: Activation, const CACHE: bool, const MTP: bool>(
    matrix: &[Block],
    input: &[A],
    out: &mut [f32],
    scales: &[f32],
    next: Option<&[Block]>,
) {
    if let Some(next) = next {
        assert_eq!(next.len(), input.len());
    }
    if CACHE {
        assert_eq!(matrix.len(), scales.len());
    }
    use core::arch::x86_64::*;
    // VNNI multiplies unsigned by signed. Add 128 to weights with XOR,
    // then start every row at -128 * sum(x) in each four-byte lane.
    unsafe {
        let mut acc = [_mm256_setzero_ps(); N];
        let bias = _mm256_set1_epi8(-128);
        // The token projection is identical in all four residual streams.
        // Broadcast the unreduced accumulator so rounding stays unchanged.
        let shared = if MTP { 64 } else { 0 };
        if MTP {
            for (w, x) in matrix[..shared].iter().zip(input) {
                let xv = _mm256_loadu_si256(x.bytes().as_ptr().cast());
                let wv = _mm256_xor_si256(_mm256_loadu_si256(w.values.as_ptr().cast()), bias);
                let v = _mm256_cvtepi32_ps(_mm256_dpbusd_epi32(x.bias(xv), wv, xv));
                acc[0] = _mm256_fmadd_ps(v, _mm256_set1_ps(x.factor() * w.factor()), acc[0]);
            }
            acc = [acc[0]; N];
        }
        for (k, x) in input[shared..].iter().enumerate() {
            let k = k + shared;
            // Two Q8_0 blocks span 68 bytes. Request about one cache line
            // per two blocks, keeping the arithmetic and reduction unchanged.
            if let Some(next) = next {
                if k % 2 == 0 {
                    _mm_prefetch::<_MM_HINT_T0>(next.as_ptr().add(k).cast());
                }
            }
            let dx = x.factor();
            let xv = _mm256_loadu_si256(x.bytes().as_ptr().cast());
            let correction = x.bias(xv);
            for r in 0..N {
                let index = r * input.len() + k;
                let w = matrix.get_unchecked(index);
                let factor = if CACHE {
                    // Same bounds as the corresponding matrix block.
                    *scales.get_unchecked(index)
                } else {
                    w.factor()
                };
                let wv = _mm256_xor_si256(_mm256_loadu_si256(w.values.as_ptr().cast()), bias);
                let v = _mm256_cvtepi32_ps(_mm256_dpbusd_epi32(correction, wv, xv));
                acc[r] = _mm256_fmadd_ps(v, _mm256_set1_ps(dx * factor), acc[r]);
            }
        }
        for (&v, y) in acc.iter().zip(out) {
            let a = _mm_add_ps(_mm256_extractf128_ps::<1>(v), _mm256_castps256_ps128(v));
            let b = _mm_add_ps(a, _mm_movehl_ps(a, a));
            *y = _mm_cvtss_f32(_mm_add_ss(b, _mm_movehdup_ps(b)));
        }
    }
}
#[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
#[inline(always)]
fn native_scale(b: &Block) -> f32 {
    let value: f32;
    unsafe {
        core::arch::asm!("fcvt {v:s}, {h:h}",v=out(vreg) value,
            h=in(vreg) u16::from_le_bytes(b.scale),options(pure,nomem,nostack));
    }
    value
}

#[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
#[inline(always)]
fn rows_impl<const N: usize, A: Activation, const CACHE: bool, const MTP: bool>(
    matrix: &[Block],
    input: &[A],
    out: &mut [f32],
    scales: &[f32],
) {
    if CACHE {
        assert_eq!(matrix.len(), scales.len());
    }
    use core::arch::aarch64::*;
    // Even and odd blocks have independent accumulators. Keep the four
    // partial sums in registers until the row is finished.
    unsafe {
        let mut acc = [[vdupq_n_f32(0.); N]; 2];
        let shared = if MTP { 64 } else { 0 };
        if MTP {
            let mut even = vdupq_n_f32(0.);
            let mut odd = even;
            let add = |sum, k: usize| {
                let (w, x) = (&matrix[k], &input[k]);
                let v = vcvtq_f32_s32(partial_bytes(&w.values, x.bytes()));
                vfmaq_n_f32(sum, v, x.factor() * w.factor())
            };
            for k in 0..32 {
                even = add(even, k * 2);
                odd = add(odd, k * 2 + 1);
            }
            acc = [[even; N], [odd; N]];
        }
        let mut add = |k: usize, x: &A, lane: usize| {
            let dx = x.factor();
            for r in 0..N {
                let index = r * input.len() + k;
                let w = matrix.get_unchecked(index);
                let factor = if CACHE {
                    // Same bounds as the corresponding matrix block.
                    *scales.get_unchecked(index)
                } else {
                    w.factor()
                };
                let v = vcvtq_f32_s32(partial_bytes(&w.values, x.bytes()));
                acc[lane][r] = vfmaq_n_f32(acc[lane][r], v, dx * factor);
            }
        };
        let mut pairs = input[shared..].chunks_exact(2);
        for (i, pair) in pairs.by_ref().enumerate() {
            let i = i + shared / 2;
            add(2 * i, &pair[0], 0);
            add(2 * i + 1, &pair[1], 1);
        }
        if let [x] = pairs.remainder() {
            add(input.len() - 1, x, 0);
        }
        for (r, y) in out.iter_mut().enumerate().take(N) {
            *y = vaddvq_f32(acc[0][r]) + vaddvq_f32(acc[1][r]);
        }
    }
}

#[cfg(not(any(
    all(target_arch = "aarch64", target_feature = "dotprod"),
    all(
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512vl",
        target_feature = "f16c",
        target_feature = "fma"
    )
)))]
#[inline(always)]
fn rows_impl<const N: usize, A: Activation, const CACHE: bool, const MTP: bool>(
    matrix: &[Block],
    input: &[A],
    out: &mut [f32],
    scales: &[f32],
) {
    if CACHE {
        assert_eq!(matrix.len(), scales.len());
    }
    let mut sums = [0f32; N];
    for (k, x) in input.iter().enumerate() {
        let dx = x.factor();
        for r in 0..N {
            // matvec checked the full product, and this group has N rows.
            let w = unsafe { matrix.get_unchecked(r * input.len() + k) };
            sums[r] += w
                .values
                .iter()
                .zip(x.bytes())
                .map(|(&a, &b)| a as i32 * b as i32)
                .sum::<i32>() as f32
                * (dx * if CACHE { scales[r * input.len() + k] } else { scale(w) });
        }
    }
    out.copy_from_slice(&sums);
}

/// Writes one result per row. Rejects inconsistent dimensions before writing.
pub fn matvec(matrix: &[Block], input: &[Block], out: &mut [f32]) -> bool {
    matvec_rows::<4>(matrix, input, out)
}

/// Share one activation load across R independent accumulators.
pub fn matvec_rows<const R: usize>(matrix: &[Block], input: &[Block], out: &mut [f32]) -> bool {
    apply_rows::<R>(matrix, input, out)
}
pub fn single_rows<const R: usize>(matrix: &[Block], input: &[Single], out: &mut [f32]) -> bool {
    apply_rows::<R>(matrix, input, out)
}
fn apply_rows<const R: usize>(
    matrix: &[Block],
    input: &[impl Activation],
    out: &mut [f32],
) -> bool {
    assert!(R > 0);
    if input.is_empty() || input.len().checked_mul(out.len()) != Some(matrix.len()) {
        return false;
    }
    let mut i = 0;
    while out.len() - i >= R {
        // The loop guard guarantees R complete rows in both slices.
        unsafe {
            rows::<R>(
                matrix.get_unchecked(i * input.len()..),
                input,
                out.get_unchecked_mut(i..i + R),
            );
        }
        i += R;
    }
    while i < out.len() {
        // i is still inside the validated matrix.
        unsafe {
            rows::<1>(
                matrix.get_unchecked(i * input.len()..),
                input,
                out.get_unchecked_mut(i..i + 1),
            );
        }
        i += 1;
    }
    true
}

#[cfg(feature = "runtime")]
pub mod coarse;

/// Six contiguous inputs, output indexed by weight row then sequence.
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
/// Transpose activation streams once per matrix so every worker reads
/// contiguous vectors and shares the same decoded activation scales.
pub mod packed {
    use super::*;
    #[repr(C, align(32))]
    pub struct Tile<const N: usize> {
        values: [[i8; 32]; N],
        scales: [f32; N],
    }
    pub type Six = Tile<6>;
    #[inline]
    pub fn pack(input: &[Block]) -> impl Iterator<Item = Six> + '_ {
        pack_columns::<6>(input)
    }
    pub fn pack_columns<const N: usize>(input: &[Block]) -> impl Iterator<Item = Tile<N>> + '_ {
        assert!(N > 0 && input.len().is_multiple_of(N));
        let n = input.len() / N;
        (0..n).map(move |k| Tile {
            values: core::array::from_fn(|i| {
                let v = input[i * n + k].values;
                #[cfg(target_arch = "x86_64")]
                let v = v.map(|a| a ^ -128);
                v
            }),
            scales: core::array::from_fn(|i| scale(&input[i * n + k])),
        })
    }
    #[cfg(target_arch = "x86_64")]
    const LANES: usize = 8;
    #[cfg(target_arch = "aarch64")]
    const LANES: usize = 4;
    #[repr(C, align(64))]
    pub struct Expanded {
        values: [[i8; 32]; 6],
        scales: [[f32; LANES]; 6],
    }
    #[inline]
    pub fn expand(input: &[Block]) -> impl Iterator<Item = Expanded> + '_ {
        pack(input).map(|b| Expanded {
            values: b.values,
            scales: b.scales.map(|s| [s; LANES]),
        })
    }
    // For unsigned weight × signed input VNNI, subtract 128 times
    // each four-byte input sum once, independent of output row count.
    #[cfg(target_arch = "x86_64")]
    #[repr(C, align(32))]
    pub struct Corrected {
        raw: Six,
        bias: [[i32; 8]; 6],
    }
    #[cfg(target_arch = "x86_64")]
    #[inline]
    pub fn corrected(input: &[Block]) -> impl Iterator<Item = Corrected> + '_ {
        assert!(input.len().is_multiple_of(6));
        let n = input.len() / 6;
        (0..n).map(move |k| {
            let values = core::array::from_fn(|i| input[i * n + k].values);
            Corrected {
                bias: values.each_ref().map(lane_correction),
                raw: Six {
                    values,
                    scales: core::array::from_fn(|i| scale(&input[i * n + k])),
                },
            }
        })
    }
    #[cfg(target_arch = "x86_64")]
    impl Columns for Corrected {
        #[inline(always)]
        fn bytes(&self) -> &[[i8; 32]; 6] {
            &self.raw.values
        }
        #[inline(always)]
        fn pair(&self, j: usize) -> core::arch::x86_64::__m512 {
            self.raw.pair(j)
        }
        #[inline(always)]
        fn bias(&self) -> Option<&[[i32; 8]; 6]> {
            Some(&self.bias)
        }
    }
    trait Columns {
        #[cfg(target_arch = "x86_64")]
        fn bias(&self) -> Option<&[[i32; 8]; 6]> {
            None
        }
        fn bytes(&self) -> &[[i8; 32]; 6];
        #[cfg(target_arch = "x86_64")]
        fn pair(&self, j: usize) -> core::arch::x86_64::__m512;
        #[cfg(target_arch = "aarch64")]
        fn factor(&self, j: usize) -> core::arch::aarch64::float32x4_t;
    }
    impl Columns for Six {
        #[inline(always)]
        fn bytes(&self) -> &[[i8; 32]; 6] {
            &self.values
        }
        #[cfg(target_arch = "x86_64")]
        #[inline(always)]
        fn pair(&self, j: usize) -> core::arch::x86_64::__m512 {
            use core::arch::x86_64::*;
            let pair = &self.scales.as_chunks::<2>().0[j];
            unsafe {
                let lanes = _mm512_setr_epi32(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1);
                let scales = _mm_loadl_epi64(pair.as_ptr().cast());
                _mm512_permutexvar_ps(lanes, _mm512_castps128_ps512(_mm_castsi128_ps(scales)))
            }
        }
        #[cfg(target_arch = "aarch64")]
        #[inline(always)]
        fn factor(&self, j: usize) -> core::arch::aarch64::float32x4_t {
            unsafe { core::arch::aarch64::vdupq_n_f32(self.scales[j]) }
        }
    }
    impl Columns for Expanded {
        #[inline(always)]
        fn bytes(&self) -> &[[i8; 32]; 6] {
            &self.values
        }
        #[cfg(target_arch = "x86_64")]
        #[inline(always)]
        fn pair(&self, j: usize) -> core::arch::x86_64::__m512 {
            let pair = &self.scales.as_chunks::<2>().0[j];
            unsafe { core::arch::x86_64::_mm512_load_ps(pair.as_ptr().cast()) }
        }
        #[cfg(target_arch = "aarch64")]
        #[inline(always)]
        fn factor(&self, j: usize) -> core::arch::aarch64::float32x4_t {
            unsafe { core::arch::aarch64::vld1q_f32(self.scales[j].as_ptr()) }
        }
    }
    pub fn apply_expanded(w: &[Block], p: &[Expanded], out: &mut [[f32; 6]]) -> bool {
        if p.is_empty() || p.len().checked_mul(out.len()) != Some(w.len()) {
            return false;
        }
        for (r, y) in w.chunks_exact(p.len()).zip(out) {
            #[cfg(target_arch = "aarch64")]
            {
                *y = dot(r, p);
            }
            #[cfg(target_arch = "x86_64")]
            {
                *y = reduce_pairs(accumulate512::<1>(r, p))[0];
            }
        }
        true
    }
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn dot<T: Columns>(w: &[Block], p: &[T]) -> [f32; 6] {
        use core::arch::aarch64::*;
        unsafe {
            let mut acc = [[vdupq_n_f32(0.); 6]; 2];
            let mut add = |a: &Block, b: &T, l: usize| {
                let s = native_scale(a);
                for j in 0..6 {
                    let v = vcvtq_f32_s32(partial_bytes(&a.values, &b.bytes()[j]));
                    acc[l][j] = vfmaq_f32(acc[l][j], v, vmulq_n_f32(b.factor(j), s));
                }
            };
            let mut it = w.chunks_exact(2);
            for (pair, x) in it.by_ref().zip(p.chunks_exact(2)) {
                add(&pair[0], &x[0], 0);
                add(&pair[1], &x[1], 1);
            }
            if let [a] = it.remainder() {
                add(a, p.last().unwrap(), 0)
            }
            core::array::from_fn(|j| vaddvq_f32(acc[0][j]) + vaddvq_f32(acc[1][j]))
        }
    }
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn dot(w: &[Block], p: &[Six]) -> [f32; 6] {
        use core::arch::x86_64::*;
        unsafe {
            let mut acc = [_mm256_setzero_ps(); 6];
            for (a, b) in w.iter().zip(p) {
                let s = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(
                    u16::from_le_bytes(a.scale) as i32
                )));
                let v = _mm256_loadu_si256(a.values.as_ptr().cast());
                let correction = _mm256_sub_epi32(
                    _mm256_setzero_si256(),
                    _mm256_dpbusd_epi32(_mm256_setzero_si256(), _mm256_set1_epi8(-128), v),
                );
                for j in 0..6 {
                    // Six starts with six 32-byte vectors and is 32-byte aligned.
                    let u = _mm256_load_si256(b.values[j].as_ptr().cast());
                    let d = _mm256_cvtepi32_ps(_mm256_dpbusd_epi32(correction, u, v));
                    acc[j] = _mm256_fmadd_ps(d, _mm256_set1_ps(s * b.scales[j]), acc[j]);
                }
            }
            acc.map(|v| {
                let a = _mm_add_ps(_mm256_extractf128_ps::<1>(v), _mm256_castps256_ps128(v));
                let b = _mm_add_ps(a, _mm_movehl_ps(a, a));
                _mm_cvtss_f32(_mm_add_ss(b, _mm_movehdup_ps(b)))
            })
        }
    }
    /// Each half of a ZMM register is a separate column. Preserve the
    /// eight-lane FMA chain and the final reduction of the YMM path.
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn accumulate512<const R: usize>(
        w: &[Block],
        p: &[impl Columns],
    ) -> [[core::arch::x86_64::__m512; 3]; R] {
        use core::arch::x86_64::*;
        unsafe {
            let mut acc = [[_mm512_setzero_ps(); 3]; R];

            for (k, b) in p.iter().enumerate() {
                let mut weights = [_mm512_setzero_si512(); R];
                let mut corrections = weights;
                let mut factors = [_mm512_setzero_ps(); R];
                for r in 0..R {
                    // apply512_rows supplies exactly R complete rows.
                    let a = w.get_unchecked(r * p.len() + k);
                    let s = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(
                        u16::from_le_bytes(a.scale) as i32,
                    )));
                    factors[r] = _mm512_set1_ps(s);
                    weights[r] =
                        _mm512_broadcast_i64x4(_mm256_loadu_si256(a.values.as_ptr().cast()));
                    if b.bias().is_some() {
                        weights[r] = _mm512_xor_si512(weights[r], _mm512_set1_epi8(-128));
                    } else {
                        corrections[r] = _mm512_sub_epi32(
                            _mm512_setzero_si512(),
                            _mm512_dpbusd_epi32(
                                _mm512_setzero_si512(),
                                _mm512_set1_epi8(-128),
                                weights[r],
                            ),
                        );
                    }
                }
                for (j, pair) in b.bytes().as_chunks::<2>().0.iter().enumerate() {
                    let u = _mm512_loadu_si512(pair.as_ptr().cast());

                    let dx = b.pair(j);
                    for r in 0..R {
                        let d = _mm512_cvtepi32_ps(if let Some(bias) = b.bias() {
                            let c = _mm512_loadu_si512(bias.as_chunks::<2>().0[j].as_ptr().cast());
                            _mm512_dpbusd_epi32(c, weights[r], u)
                        } else {
                            _mm512_dpbusd_epi32(corrections[r], u, weights[r])
                        });
                        acc[r][j] = _mm512_fmadd_ps(d, _mm512_mul_ps(factors[r], dx), acc[r][j]);
                    }
                }
            }
            acc
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[repr(C, align(64))]
    pub struct Dual {
        values: [[i8; 32]; 2],
        correction: [[i32; 8]; 2],
        scales: [f32; 16],
    }
    #[cfg(target_arch = "x86_64")]
    #[inline]
    pub fn dual(input: &[Block]) -> impl Iterator<Item = Dual> + '_ {
        assert!(input.len().is_multiple_of(2));
        let (lo, hi) = input.split_at(input.len() / 2);
        lo.iter().zip(hi).map(|(a, b)| {
            let scales = [a.factor(), b.factor()];
            Dual {
                values: [a.values, b.values],
                correction: [lane_correction(&a.values), lane_correction(&b.values)],
                scales: core::array::from_fn(|i| scales[i / 8]),
            }
        })
    }

    // One position per YMM half, with the signed dot bias paid once at pack time.
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn dual_rows<const R: usize>(w: &[Block], p: &[Dual]) -> [[f32; 2]; R] {
        use core::arch::x86_64::*;
        debug_assert_eq!(w.len(), R * p.len());
        unsafe {
            let mut acc = [[_mm512_setzero_ps(); 1]; R];
            for (k, b) in p.iter().enumerate() {
                let x = _mm512_load_si512(b.values.as_ptr().cast());
                let bias = _mm512_load_si512(b.correction.as_ptr().cast());
                let dx = _mm512_load_ps(b.scales.as_ptr());
                for r in 0..R {
                    // The caller splits w into exactly R complete rows.
                    let a = w.get_unchecked(r * p.len() + k);
                    let v = _mm512_broadcast_i64x4(_mm256_loadu_si256(a.values.as_ptr().cast()));
                    let u = _mm512_xor_si512(v, _mm512_set1_epi8(-128));
                    let d = _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(bias, u, x));
                    acc[r][0] = _mm512_fmadd_ps(
                        d,
                        _mm512_mul_ps(dx, _mm512_set1_ps(a.factor())),
                        acc[r][0],
                    );
                }
            }
            reduce_pairs(acc)
        }
    }
    // Keep the two positions in separate YMM registers. Reuse the shifted
    // weight bytes and half conversion while keeping each FMA chain intact.
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn dual_kernel<const R: usize, const YMM: bool>(w: &[Block], p: &[Dual]) -> [[f32; 2]; R] {
        if !YMM {
            return dual_rows::<R>(w, p);
        }
        use core::arch::x86_64::*;
        debug_assert_eq!(w.len(), R * p.len());
        unsafe {
            let mut acc = [[_mm256_setzero_ps(); 2]; R];
            for (k, b) in p.iter().enumerate() {
                let inputs = b
                    .values
                    .each_ref()
                    .map(|x| _mm256_loadu_si256(x.as_ptr().cast()));
                let bias = b
                    .correction
                    .each_ref()
                    .map(|x| _mm256_loadu_si256(x.as_ptr().cast()));
                for r in 0..R {
                    // apply_dual_impl passes R complete rows of p.len() blocks.
                    let a = w.get_unchecked(r * p.len() + k);
                    let v = _mm256_xor_si256(
                        _mm256_loadu_si256(a.values.as_ptr().cast()),
                        _mm256_set1_epi8(-128),
                    );
                    let scale = a.factor();
                    for c in 0..2 {
                        let dot = _mm256_cvtepi32_ps(_mm256_dpbusd_epi32(bias[c], v, inputs[c]));
                        acc[r][c] = _mm256_fmadd_ps(
                            dot,
                            _mm256_set1_ps(scale * b.scales[c * 8]),
                            acc[r][c],
                        );
                    }
                }
            }
            acc.map(|row| {
                row.map(|v| {
                    let a = _mm_add_ps(_mm256_extractf128_ps::<1>(v), _mm256_castps256_ps128(v));
                    let b = _mm_add_ps(a, _mm_movehl_ps(a, a));
                    _mm_cvtss_f32(_mm_add_ss(b, _mm_movehdup_ps(b)))
                })
            })
        }
    }
    #[cfg(target_arch = "x86_64")]
    pub fn apply_dual<const N: usize>(w: &[Block], p: &[Dual], out: &mut [[f32; N]]) -> bool {
        N == 2 && apply_dual_impl::<4, N, false>(w, p, out)
    }
    #[cfg(target_arch = "x86_64")]
    pub fn apply_dual_ymm<const N: usize>(w: &[Block], p: &[Dual], out: &mut [[f32; N]]) -> bool {
        N == 2 && apply_dual_impl::<4, N, true>(w, p, out)
    }
    #[cfg(target_arch = "x86_64")]
    pub fn dual_prefix(w: &[Block], p: &[Dual], out: &mut [[f32; 6]]) -> bool {
        apply_dual_impl::<8, 6, false>(w, p, out)
    }
    #[cfg(target_arch = "x86_64")]
    pub fn dual_prefix_four<const YMM: bool>(
        w: &[Block],
        p: &[Dual],
        out: &mut [[f32; 6]],
    ) -> bool {
        dual_prefix_rows::<4, YMM>(w, p, out)
    }
    #[cfg(target_arch = "x86_64")]
    pub fn dual_prefix_rows<const R: usize, const YMM: bool>(
        w: &[Block],
        p: &[Dual],
        out: &mut [[f32; 6]],
    ) -> bool {
        matches!(R, 1 | 2 | 4) && apply_dual_impl::<R, 6, YMM>(w, p, out)
    }
    #[cfg(target_arch = "x86_64")]
    fn apply_dual_impl<const R: usize, const N: usize, const YMM: bool>(
        w: &[Block],
        p: &[Dual],
        out: &mut [[f32; N]],
    ) -> bool {
        if N < 2 || p.is_empty() || p.len().checked_mul(out.len()) != Some(w.len()) {
            return false;
        }
        let mut rows = w.chunks_exact(R * p.len());
        let mut dst = out.chunks_exact_mut(R);
        for (r, y) in rows.by_ref().zip(dst.by_ref()) {
            for (d, v) in y.iter_mut().zip(dual_kernel::<R, YMM>(r, p)) {
                d[..2].copy_from_slice(&v);
            }
        }
        for (r, y) in rows
            .remainder()
            .chunks_exact(p.len())
            .zip(dst.into_remainder())
        {
            y[..2].copy_from_slice(&dual_kernel::<1, YMM>(r, p)[0]);
        }
        true
    }

    // A ZMM holds two output rows, one per YMM half. Both positions reuse
    // the shifted weights and the same two FP16 scales. Preserve K order.
    #[cfg(target_arch = "x86_64")]
    pub fn cross_prefix<const PAIRS: usize>(
        w: &[Block],
        p: &[Dual],
        out: &mut [[f32; 6]],
    ) -> bool {
        cross_impl::<PAIRS, false, 0>(w, p, out)
    }

    #[cfg(target_arch = "x86_64")]
    pub fn grouped_cross_prefix(w: &[Block], p: &[Dual], out: &mut [[f32; 6]]) -> bool {
        cross_impl::<4, true, 0>(w, p, out)
    }

    // Qwen4 GDN: specialize QKVZ and output strides to keep the eight
    // addresses independent, including when workers receive a partial tile.
    #[cfg(target_arch = "x86_64")]
    pub fn fixed_cross_prefix(w: &[Block], p: &[Dual], out: &mut [[f32; 6]]) -> bool {
        match p.len() {
            64 => cross_impl::<4, true, 64>(w, p, out),
            128 => cross_impl::<4, true, 128>(w, p, out),
            _ => grouped_cross_prefix(w, p, out),
        }
    }

    #[cfg(target_arch = "x86_64")]
    fn cross_impl<const PAIRS: usize, const GROUP: bool, const STRIDE: usize>(
        w: &[Block],
        p: &[Dual],
        out: &mut [[f32; 6]],
    ) -> bool {
        const { assert!(!GROUP || PAIRS == 4) }
        use core::arch::x86_64::*;
        const { assert!(PAIRS == 1 || PAIRS == 2 || PAIRS == 4) }
        if STRIDE != 0 && p.len() != STRIDE {
            return false;
        }
        let n = p.len();
        if n == 0 || n.checked_mul(out.len()) != Some(w.len()) {
            return false;
        }
        let step = 2 * PAIRS;
        let tail = out.len() / step * step;
        let (body, rest) = out.split_at_mut(tail);
        for (tile, dst) in w.chunks_exact(step * n).zip(body.chunks_exact_mut(step)) {
            // SAFETY: tiles contain step full rows. Each byte load covers a
            // 32-byte field and each bias load covers eight i32 lanes.
            unsafe {
                let mut acc = [[_mm512_setzero_ps(); PAIRS]; 2];
                for (k, x) in p.iter().enumerate() {
                    let input = x.values.each_ref().map(|v| {
                        _mm512_broadcast_i64x4(_mm256_loadu_si256(v.as_ptr().cast()))
                    });
                    let bias = x.correction.each_ref().map(|v| {
                        _mm512_broadcast_i64x4(_mm256_loadu_si256(v.as_ptr().cast()))
                    });
                    // Low half: all eight row scales for input 0. High half:
                    // the same rows for input 1. Convert and multiply once.
                    let products = if GROUP {
                        let halves: [u16; 8] = core::array::from_fn(|r| {
                            u16::from_le_bytes(tile.get_unchecked(r * n + k).scale)
                        });
                        let h = _mm_loadu_si128(halves.as_ptr().cast());
                        let factors = _mm512_cvtph_ps(_mm256_broadcastsi128_si256(h));
                        let dx = _mm512_mask_blend_ps(
                            0xff00,
                            _mm512_set1_ps(x.scales[0]),
                            _mm512_set1_ps(x.scales[8]),
                        );
                        _mm512_mul_ps(factors, dx)
                    } else {
                        _mm512_setzero_ps()
                    };
                    for j in 0..PAIRS {
                        let a = tile.get_unchecked(2 * j * n + k);
                        let b = tile.get_unchecked((2 * j + 1) * n + k);
                        let lo = _mm256_loadu_si256(a.values.as_ptr().cast());
                        let hi = _mm256_loadu_si256(b.values.as_ptr().cast());
                        let bytes = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi);
                        let shifted = _mm512_xor_si512(bytes, _mm512_set1_epi8(-128));
                        let scales = if GROUP {
                            _mm512_setzero_ps()
                        } else {
                            _mm512_cvtph_ps(_mm256_set_m128i(
                                _mm_set1_epi16(i16::from_le_bytes(b.scale)),
                                _mm_set1_epi16(i16::from_le_bytes(a.scale)),
                            ))
                        };
                        for i in 0..2 {
                            let dot = _mm512_dpbusd_epi32(bias[i], shifted, input[i]);
                            let factor = if GROUP {
                                let lo = (8 * i + 2 * j) as i32;
                                let indices = _mm512_mask_blend_epi32(
                                    0xff00, _mm512_set1_epi32(lo), _mm512_set1_epi32(lo + 1),
                                );
                                _mm512_permutexvar_ps(indices, products)
                            } else {
                                _mm512_mul_ps(scales, _mm512_set1_ps(x.scales[i * 8]))
                            };
                            acc[i][j] = _mm512_fmadd_ps(
                                _mm512_cvtepi32_ps(dot),
                                factor,
                                acc[i][j],
                            );
                        }
                    }
                }
                for j in 0..PAIRS {
                    let cols = reduce_pairs::<2, 1, 2>([[acc[0][j]], [acc[1][j]]]);
                    for i in 0..2 {
                        dst[2 * j + i][..2].copy_from_slice(&[cols[0][i], cols[1][i]]);
                    }
                }
            }
        }
        dual_prefix(&w[tail * n..], p, rest)
    }

    // Unlike Dual, keep the two shifted inputs and their scalar factors only.
    // Each weight's signed correction is shared by both VNNI instructions.
    #[cfg(target_arch = "x86_64")]
    pub struct CompactPair<const SIGN: bool = false> {
        values: [[u8; 32]; 2],
        scales: [f32; 2],
    }
    #[cfg(target_arch = "x86_64")]
    pub fn compact_pair(input: &[Block]) -> impl Iterator<Item = CompactPair> + '_ {
        assert!(input.len().is_multiple_of(2));
        let (a, b) = input.split_at(input.len() / 2);
        a.iter().zip(b).map(|(x, y)| CompactPair {
            values: [x, y].map(|v| v.values.map(|q| q as u8 ^ 128)),
            scales: [x.factor(), y.factor()],
        })
    }

    // VPSIGNB can negate every activation except -128. Validate once
    // before sharing the packed input with all projection workers.
    #[cfg(target_arch = "x86_64")]
    pub fn signed_pair(input: &[Block]) -> Option<impl Iterator<Item = CompactPair<true>> + '_> {
        if input.is_empty() || input.len() % 2 != 0
            || input.iter().any(|x| x.values.contains(&i8::MIN))
        {
            return None;
        }
        let (a, b) = input.split_at(input.len() / 2);
        Some(a.iter().zip(b).map(|(x, y)| CompactPair {
            values: [x, y].map(|v| v.values.map(|q| q as u8)),
            scales: [x.factor(), y.factor()],
        }))
    }

    #[cfg(target_arch = "x86_64")]
    pub fn signed_prefix(w: &[Block], p: &[CompactPair<true>], out: &mut [[f32; 6]]) -> bool {
        if p.is_empty() || p.len().checked_mul(out.len()) != Some(w.len()) {
            return false;
        }
        for (row, dst) in w.chunks_exact(p.len()).zip(out) {
            compact_tile::<1, true>(row, p, core::slice::from_mut(dst));
        }
        true
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn compact_tile<const R: usize, const SIGN: bool>(
        w: &[Block], p: &[CompactPair<SIGN>], out: &mut [[f32; 6]],
    ) {
        use core::arch::x86_64::*;
        assert_eq!(out.len(), R);
        assert_eq!(w.len(), R * p.len());
        // SAFETY: each input and weight has 32 values, and w holds R full rows.
        unsafe {
            let mut acc = [[_mm256_setzero_ps(); 2]; R];
            for (k, x) in p.iter().enumerate() {
                let xv = x
                    .values
                    .each_ref()
                    .map(|v| _mm256_loadu_si256(v.as_ptr().cast()));
                for r in 0..R {
                    let a = w.get_unchecked(r * p.len() + k);
                    let v = _mm256_loadu_si256(a.values.as_ptr().cast());
                    let scale = a.factor();
                    let correction = if SIGN { _mm256_setzero_si256() } else { a.bias(v) };
                    for c in 0..2 {
                        let (u, signed) = if SIGN {
                            (_mm256_abs_epi8(v), _mm256_sign_epi8(xv[c], v))
                        } else {
                            (xv[c], v)
                        };
                        let dot = _mm256_cvtepi32_ps(_mm256_dpbusd_epi32(correction, u, signed));
                        acc[r][c] =
                            _mm256_fmadd_ps(dot, _mm256_set1_ps(scale * x.scales[c]), acc[r][c]);
                    }
                }
            }
            for (d, row) in out.iter_mut().zip(acc) {
                for (val, v) in d.iter_mut().zip(row) {
                    let a = _mm_add_ps(_mm256_extractf128_ps::<1>(v), _mm256_castps256_ps128(v));
                    let b = _mm_add_ps(a, _mm_movehl_ps(a, a));
                    *val = _mm_cvtss_f32(_mm_add_ss(b, _mm_movehdup_ps(b)));
                }
            }
        }
    }
    // Two positions in one ZMM, retaining CompactPair's 72-byte footprint.
    // Subtract unsigned bias in i32 before conversion, including for -128.
    #[cfg(target_arch = "x86_64")]
    fn compact_zmm_tile<const R: usize>(w: &[Block], p: &[CompactPair], out: &mut [[f32; 6]]) {
        compact_zmm_input::<R>(w, p.len(), out, |k| (&p[k].values, p[k].scales));
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn compact_zmm_input<'a, const R: usize>(
        w: &[Block], n: usize, out: &mut [[f32; 6]],
        input: impl Fn(usize) -> (&'a [[u8; 32]; 2], [f32; 2]),
    ) {
        use core::arch::x86_64::*;
        assert_eq!(out.len(), R);
        assert_eq!(w.len(), R * n);
        // SAFETY: values holds two contiguous 32-byte arrays. Every row
        // contains n blocks. Each weight load covers exactly 32 bytes.
        unsafe {
            let mut acc = [_mm512_setzero_ps(); R];
            for k in 0..n {
                let (values, factors) = input(k);
                let xv = _mm512_loadu_si512(values.as_ptr().cast());
                let scales = _mm512_mask_blend_ps(
                    0xff00,
                    _mm512_set1_ps(factors[0]),
                    _mm512_set1_ps(factors[1]),
                );
                for r in 0..R {
                    let a = w.get_unchecked(r * n + k);
                    let v = _mm512_broadcast_i64x4(_mm256_loadu_si256(a.values.as_ptr().cast()));
                    let zero = _mm512_setzero_si512();
                    let bias = _mm512_dpbusd_epi32(zero, _mm512_set1_epi8(-128), v);
                    let raw = _mm512_dpbusd_epi32(zero, xv, v);
                    let dot = _mm512_cvtepi32_ps(_mm512_sub_epi32(raw, bias));
                    let scale = _mm512_mul_ps(scales, _mm512_set1_ps(a.factor()));
                    acc[r] = _mm512_fmadd_ps(dot, scale, acc[r]);
                }
            }
            for (d, v) in out.iter_mut().zip(acc) {
                let halves = [_mm512_castps512_ps256(v), _mm512_extractf32x8_ps::<1>(v)];
                for (val, h) in d.iter_mut().zip(halves) {
                    let a = _mm_add_ps(_mm256_extractf128_ps::<1>(h), _mm256_castps256_ps128(h));
                    let b = _mm_add_ps(a, _mm_movehl_ps(a, a));
                    *val = _mm_cvtss_f32(_mm_add_ss(b, _mm_movehdup_ps(b)));
                }
            }
        }
    }
    #[cfg(target_arch = "x86_64")]
    pub fn compact_prefix<const R: usize>(
        w: &[Block],
        p: &[CompactPair],
        out: &mut [[f32; 6]],
    ) -> bool {
        compact_rows::<R, false>(w, p, out)
    }
    #[cfg(target_arch = "x86_64")]
    pub fn compact_rows<const R: usize, const ZMM: bool>(
        w: &[Block],
        p: &[CompactPair],
        out: &mut [[f32; 6]],
    ) -> bool {
        const { assert!(matches!(R, 1 | 2 | 4)) }
        if p.is_empty() || p.len().checked_mul(out.len()) != Some(w.len()) {
            return false;
        }
        for (tile, dst) in w.chunks(R * p.len()).zip(out.chunks_mut(R)) {
            if dst.len() == R {
                if ZMM {
                    compact_zmm_tile::<R>(tile, p, dst);
                } else {
                    compact_tile::<R, false>(tile, p, dst);
                }
            } else {
                for (row, y) in tile.chunks_exact(p.len()).zip(dst) {
                    compact_tile::<1, false>(row, p, core::slice::from_mut(y));
                }
            }
        }
        true
    }

    // Combine adjacent K blocks in the integer dot only. The low and high
    // halves still update the same eight float lanes in the original order.
    #[cfg(target_arch = "x86_64")]
    pub struct Adjacent {
        bytes: [[u8; 64]; 2],
        scales: [[f32; 2]; 2],
    }

    #[cfg(target_arch = "x86_64")]
    pub fn adjacent(input: &[Block]) -> impl Iterator<Item = Adjacent> + '_ {
        assert!(input.len().is_multiple_of(4));
        let (a, b) = input.split_at(input.len() / 2);
        a.chunks_exact(2).zip(b.chunks_exact(2)).map(|(x, y)| {
            let columns = [x, y];
            Adjacent {
                bytes: columns
                    .map(|c| core::array::from_fn(|j| c[j / 32].values[j % 32] as u8 ^ 128)),
                scales: columns.map(|c| [c[0].factor(), c[1].factor()]),
            }
        })
    }

    #[cfg(target_arch = "x86_64")]
    pub fn adjacent_prefix(w: &[Block], p: &[Adjacent], out: &mut [[f32; 6]]) -> bool {
        use core::arch::x86_64::*;
        let width = 2 * p.len();
        if width == 0 || width.checked_mul(out.len()) != Some(w.len()) {
            return false;
        }
        // SAFETY: each pair has two complete 32-byte values fields and each
        // packed column contains exactly 64 bytes. Loads can be unaligned.
        unsafe {
            let zero = _mm512_setzero_si512();
            for (row, dst) in w.chunks_exact(width).zip(out) {
                let mut acc = [_mm256_setzero_ps(); 2];
                for (pair, x) in row.as_chunks::<2>().0.iter().zip(p) {
                    let [a, b] = pair
                        .each_ref()
                        .map(|v| _mm256_loadu_si256(v.values.as_ptr().cast()));
                    let values = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(a), b);
                    let correction = _mm512_sub_epi32(
                        zero,
                        _mm512_dpbusd_epi32(zero, _mm512_set1_epi8(-128), values),
                    );
                    let scales = pair.each_ref().map(|v| v.factor());
                    for (i, sum) in acc.iter_mut().enumerate() {
                        let activation = _mm512_loadu_si512(x.bytes[i].as_ptr().cast());
                        let dot =
                            _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(correction, activation, values));
                        let lo = _mm512_castps512_ps256(dot);
                        let hi = _mm512_extracti64x4_epi64::<1>(_mm512_castps_si512(dot));
                        *sum =
                            _mm256_fmadd_ps(lo, _mm256_set1_ps(scales[0] * x.scales[i][0]), *sum);
                        *sum = _mm256_fmadd_ps(
                            _mm256_castsi256_ps(hi),
                            _mm256_set1_ps(scales[1] * x.scales[i][1]),
                            *sum,
                        );
                    }
                }
                for (y, v) in dst.iter_mut().zip(acc) {
                    let a = _mm_add_ps(_mm256_extractf128_ps::<1>(v), _mm256_castps256_ps128(v));
                    let b = _mm_add_ps(a, _mm_movehl_ps(a, a));
                    *y = _mm_cvtss_f32(_mm_add_ss(b, _mm_movehdup_ps(b)));
                }
            }
        }
        true
    }

    // Sixteen 32-byte VNNI vectors and one cache line of expanded scales.
    // Pack only once so projection timing includes activation prep, not model load.
    #[cfg(target_arch = "x86_64")]
    #[repr(C, align(64))]
    pub struct Shift16 {
        values: [[u8; 32]; 16],
        scales: [f32; 16],
    }

    #[cfg(target_arch = "x86_64")]
    impl Shift16 {
        pub fn pack(g: &[Block]) -> Self {
            assert_eq!(g.len(), 16);
            Self {
                values: core::array::from_fn(|i| g[i].values.map(|v| v as u8 ^ 128)),
                scales: core::array::from_fn(|i| g[i].factor()),
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    pub fn shifted_rows<const R: usize>(w: &[Shift16], p: &[Dual], out: &mut [[f32; 6]]) {
        use core::arch::x86_64::*;
        const { assert!(matches!(R, 1 | 2 | 4)) }
        let n = p.len() / 16;
        assert!(n > 0 && n * 16 == p.len());
        assert_eq!(out.len() % R, 0);
        assert_eq!(Some(w.len()), n.checked_mul(out.len()));
        for (tile, dst) in w.chunks_exact(n * R).zip(out.chunks_exact_mut(R)) {
            // Each Dual is aligned to 64 and holds 16 lanes of each operand.
            // tile contains R complete rows of n groups of 16 vectors.
            unsafe {
                let mut acc = [[_mm512_setzero_ps(); 1]; R];
                for (k, group) in p.chunks_exact(16).enumerate() {
                    for (i, b) in group.iter().enumerate() {
                        let x = _mm512_load_si512(b.values.as_ptr().cast());
                        let bias = _mm512_load_si512(b.correction.as_ptr().cast());
                        let dx = _mm512_load_ps(b.scales.as_ptr());
                        for r in 0..R {
                            let a = tile.get_unchecked(r * n + k);
                            let v = _mm512_broadcast_i64x4(_mm256_load_si256(a.values[i].as_ptr().cast()));
                            let d = _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(bias, v, x));
                            let scale = _mm512_mul_ps(dx, _mm512_set1_ps(a.scales[i]));
                            acc[r][0] = _mm512_fmadd_ps(d, scale, acc[r][0]);
                        }
                    }
                }
                for (y, pair) in dst.iter_mut().zip(reduce_pairs::<R, 1, 2>(acc)) {
                    y[..2].copy_from_slice(&pair);
                }
            }
        }
    }

    #[cfg(all(test, target_arch = "x86_64"))]
    #[test]
    #[ignore = "paired Q8 input layout, including activation preparation"]
    fn profile_pair_planes() {
        extern crate std;
        use core::hint::black_box;
        use std::{time::Instant, vec, vec::Vec};
        #[repr(align(64))]
        struct Plane([[u8; 32]; 2]);
        for (n, rows) in [(64, 12288), (128, 2048)] {
            let blocks = |len: usize, seed: usize| {
                (0..len).map(|k| Block {
                    values: core::array::from_fn(|i| (k * 53 + i * seed + 128) as i8),
                    scale: (0x2300u16 + (k * 71 % 5000) as u16).to_le_bytes(),
                }).collect::<Vec<_>>()
            };
            let w = blocks(n * rows, 97);
            let shifted: Vec<_> = w.chunks_exact(16).map(Shift16::pack).collect();
            assert_eq!(core::mem::size_of::<Shift16>(), 576);
            let x = blocks(n * 2, 31);
            let mut reference = vec![[17.; 6]; rows];
            assert!(super::matvec_prefix::<2, 6>(&w, &x, &mut reference));
            let mut y = vec![[17.; 6]; rows];
            let mut times = [[0u128; 21]; 10];
            for pass in 0..24 {
                for j in 0..10 {
                    let mode = (pass + j) % 10;
                    y.fill([17.; 6]);
                    let start = Instant::now();
                    let x = black_box(&x);
                    let w = black_box(&w);
                    if mode == 0 {
                        assert!(super::matvec_prefix::<2, 6>(w, x, &mut y));
                    } else if mode >= 7 {
                        let p: Vec<_> = dual(x).collect();
                        let packed = black_box(&shifted);
                        match mode {
                            7 => shifted_rows::<1>(packed, &p, &mut y),
                            8 => shifted_rows::<2>(packed, &p, &mut y),
                            _ => shifted_rows::<4>(packed, &p, &mut y),
                        }
                    } else if mode <= 3 {
                        let p: Vec<_> = compact_pair(x).collect();
                        assert!(match mode {
                            1 => compact_rows::<1, true>(w, &p, &mut y),
                            2 => compact_rows::<2, true>(w, &p, &mut y),
                            _ => compact_rows::<4, true>(w, &p, &mut y),
                        });
                    } else {
                        let mut planes = Vec::with_capacity(n);
                        let mut scales = Vec::with_capacity(n);
                        for q in compact_pair(x) {
                            planes.push(Plane(q.values));
                            scales.push(q.scales);
                        }
                        let input = |k: usize| (&planes[k].0, scales[k]);
                        let r = 1 << (mode - 4);
                        for (weights, dst) in w.chunks_exact(n * r).zip(y.chunks_exact_mut(r)) {
                            match r {
                                1 => compact_zmm_input::<1>(weights, n, dst, input),
                                2 => compact_zmm_input::<2>(weights, n, dst, input),
                                _ => compact_zmm_input::<4>(weights, n, dst, input),
                            }
                        }
                    }
                    let elapsed = start.elapsed().as_nanos();
                    if pass < 3 {
                        assert!(y.iter().zip(&reference).all(|(a, b)| a.map(f32::to_bits) == b.map(f32::to_bits)));
                    } else {
                        times[mode][pass - 3] = elapsed;
                    }
                    black_box(&y);
                }
            }
            let ns = times.map(|mut v| { v.sort_unstable(); v[10] });
            std::println!("gdn_planes blocks={n} rows={rows} raw_compact124_planes124_shift124_ns={ns:?}");
        }
    }

    #[cfg(all(test, target_arch = "x86_64"))]
    #[test]
    #[ignore = "single-worker synthetic GDN projection timing"]
    fn profile_grouped_cross() {
        extern crate std;
        use core::hint::black_box;
        use std::{time::Instant, vec, vec::Vec};
        for (n, rows) in [(64, 12288), (128, 2048)] {
            let blocks = |len: usize, seed: usize| {
                (0..len)
                    .map(|k| Block {
                        values: core::array::from_fn(|i| (k * 53 + i * seed + 128) as i8),
                        scale: (0x2300u16 + (k * 71 % 5000) as u16).to_le_bytes(),
                    })
                    .collect::<Vec<_>>()
            };
            let w = blocks(n * rows, 97);
            let x = blocks(n * 2, 31);
            let p: Vec<_> = dual(&x).collect();
            let mut reference = vec![[17.; 6]; rows];
            assert!(super::matvec_prefix::<2, 6>(&w, &x, &mut reference));
            let mut y = vec![[17.; 6]; rows];
            let mut timings = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
            for pass in 0..13 {
                for offset in 0..4 {
                    let mode = (pass + offset) % 4;
                    let start = Instant::now();
                    assert!(match mode {
                        0 => super::matvec_prefix::<2, 6>(&w, &x, &mut y),
                        1 => cross_prefix::<4>(&w, &p, &mut y),
                        2 => grouped_cross_prefix(&w, &p, &mut y),
                        _ => fixed_cross_prefix(&w, &p, &mut y),
                    });
                    let elapsed = start.elapsed().as_nanos();
                    if pass == 0 {
                        assert!(black_box(&y)
                            .iter()
                            .zip(&reference)
                            .all(|(a, b)| a.map(f32::to_bits) == b.map(f32::to_bits)));
                    } else {
                        timings[mode].push(elapsed);
                        black_box(&y);
                    }
                    y.fill([17.; 6]);
                }
            }
            let ns = timings.map(|mut t| {
                t.sort_unstable();
                (t[5] + t[6]) / 2
            });
            std::println!("gdn_cross blocks={n} rows={rows} median_ns_default_524_534_544={ns:?}");
        }
    }

    #[cfg(all(test, target_arch = "x86_64"))]
    #[test]
    fn dual_matches_columns() {
        extern crate std;
        use std::vec::Vec;
        let blocks = |n: usize, seed: usize| {
            (0..n)
                .map(|k| Block {
                    values: core::array::from_fn(|i| (k * 53 + i * seed + 128) as i8),
                    scale: (0x2300u16 + (k * 71 % 5000) as u16).to_le_bytes(),
                })
                .collect::<Vec<_>>()
        };
        for k in [1, 8, 63, 64, 128] {
            let x = blocks(2 * k, 31);
            let w = blocks(11 * k, 97);
            let mut a = [[0.; 2]; 11];
            let mut b = a;
            assert!(matvec_columns(&w, &x, &mut a));
            let packed: Vec<_> = compact_pair(&x).collect();
            if k % 2 == 0 {
                let pairs: Vec<_> = adjacent(&x).collect();
                let mut out = [[17.; 6]; 11];
                assert!(!adjacent_prefix(&w[1..], &pairs, &mut out));
                assert!(adjacent_prefix(&w, &pairs, &mut out));
                for (y, expected) in out.iter().zip(a) {
                    assert_eq!([y[0], y[1]].map(f32::to_bits), expected.map(f32::to_bits));
                    assert_eq!(y[2..], [17.; 4]);
                }
            }
            assert_eq!(core::mem::size_of::<CompactPair>(), 72);
            for kernel in [
                compact_prefix::<1>,
                compact_prefix::<2>,
                compact_prefix::<4>,
                compact_rows::<1, true>,
                compact_rows::<2, true>,
                compact_rows::<4, true>,
            ] {
                let mut dst = [[17.; 6]; 11];
                assert!(!kernel(&w[1..], &packed, &mut dst));
                assert!(kernel(&w, &packed, &mut dst));
                for (y, expected) in dst.iter().zip(a) {
                    assert_eq!(y[..2], expected);
                    assert_eq!(y[2..], [17.; 4]);
                }
            }
            let p: Vec<_> = dual(&x).collect();
            assert!(apply_dual(&w, &p, &mut b));
            assert_eq!(
                a.map(|v| v.map(f32::to_bits)),
                b.map(|v| v.map(f32::to_bits))
            );
            assert!(!apply_dual(&w[1..], &p, &mut b));
            for kernel in [
                dual_prefix,
                cross_prefix::<1>,
                cross_prefix::<2>,
                cross_prefix::<4>,
                grouped_cross_prefix,
                fixed_cross_prefix,
                dual_prefix_four::<true>,
                dual_prefix_four::<false>,
                dual_prefix_rows::<1, false>,
                dual_prefix_rows::<2, false>,
            ] {
                let mut tile = [[-123.; 6]; 11];
                assert!(kernel(&w, &p, &mut tile));
                for (row, expected) in tile.iter().zip(a) {
                    assert_eq!(
                        [row[0], row[1]].map(f32::to_bits),
                        expected.map(f32::to_bits)
                    );
                    assert_eq!(row[2..], [-123.; 4]);
                }
                assert!(!kernel(&w[1..], &p, &mut tile));
            }
            b.fill([f32::NAN; 2]);
            assert!(apply_dual_ymm(&w, &p, &mut b));
            assert_eq!(
                a.map(|v| v.map(f32::to_bits)),
                b.map(|v| v.map(f32::to_bits))
            );
            assert!(!apply_dual_ymm(&w[1..], &p, &mut b));
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn reduce_pairs<const R: usize, const P: usize, const N: usize>(
        acc: [[core::arch::x86_64::__m512; P]; R],
    ) -> [[f32; N]; R] {
        assert_eq!(N, 2 * P);
        use core::arch::x86_64::*;
        unsafe {
            acc.map(|acc| {
                let mut y = [0.; N];
                for (pair, v) in y.chunks_exact_mut(2).zip(acc) {
                    let halves = [
                        _mm512_castps512_ps256(v),
                        _mm512_castps512_ps256(_mm512_shuffle_f32x4::<0xee>(v, v)),
                    ];
                    for (dst, h) in pair.iter_mut().zip(halves) {
                        let a =
                            _mm_add_ps(_mm256_extractf128_ps::<1>(h), _mm256_castps256_ps128(h));
                        let b = _mm_add_ps(a, _mm_movehl_ps(a, a));
                        *dst = _mm_cvtss_f32(_mm_add_ss(b, _mm_movehdup_ps(b)));
                    }
                }
                y
            })
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn finish_pairs<const R: usize>(
        acc: [[core::arch::x86_64::__m512; 3]; R],
        out: &mut [[f32; 6]; R],
    ) {
        use core::arch::x86_64::*;
        const {
            assert!(R % 2 == 0);
        }
        for (ab, dst) in acc
            .as_chunks::<2>()
            .0
            .iter()
            .zip(out.as_chunks_mut::<2>().0)
        {
            // Each 128-bit lane carries one of A-even, A-odd, B-even,
            // B-odd. Reduce 8 -> 4 -> 2 -> 1 in the original order.
            unsafe {
                let four = |i: usize| {
                    let (a, b) = (ab[0][i], ab[1][i]);
                    _mm512_add_ps(
                        _mm512_shuffle_f32x4::<0xdd>(a, b),
                        _mm512_shuffle_f32x4::<0x88>(a, b),
                    )
                };
                let (u, v, w) = (four(0), four(1), four(2));
                let a = _mm512_add_ps(
                    _mm512_shuffle_ps::<0x44>(u, v),
                    _mm512_shuffle_ps::<0xee>(u, v),
                );
                let b = _mm512_add_ps(w, _mm512_permute_ps::<0x4e>(w));
                let r = _mm512_add_ps(
                    _mm512_shuffle_ps::<0x88>(a, b),
                    _mm512_shuffle_ps::<0xdd>(a, b),
                );
                let order = _mm512_setr_epi32(0, 4, 1, 5, 2, 6, 8, 12, 9, 13, 10, 14, 0, 0, 0, 0);
                // Only the twelve floats in the two complete output rows are written.
                _mm512_mask_storeu_ps(
                    dst.as_flattened_mut().as_mut_ptr(),
                    0xfff,
                    _mm512_permutexvar_ps(order, r),
                );
            }
        }
    }

    // Keep the three activation pairs live, consuming one weight
    // row at a time. No panel copy or unsigned weight storage.
    #[cfg(target_arch = "x86_64")]
    pub fn apply_stream<const R: usize>(
        w: &[Block],
        p: &[Corrected],
        out: &mut [[f32; 6]],
    ) -> bool {
        stream_kernel::<R, false>(w, p, out)
    }

    #[cfg(target_arch = "x86_64")]
    pub(super) fn stream_kernel<const R: usize, const PAIRED: bool>(
        w: &[Block],
        p: &[Corrected],
        out: &mut [[f32; 6]],
    ) -> bool {
        use core::arch::x86_64::*;
        const {
            assert!(R == 4 || R == 6);
        }
        if p.is_empty() || p.len().checked_mul(out.len()) != Some(w.len()) {
            return false;
        }
        let (tiles, tail) = out.as_chunks_mut::<R>();
        if tiles.is_empty() {
            return apply_corrected::<2>(w, p, tail);
        }
        let mut rows = w.chunks_exact(p.len() * R);
        for (tile, y) in rows.by_ref().zip(tiles) {
            // Each tile covers R full rows. The two 32-byte inputs and
            // two 8-lane bias vectors form one complete 64-byte load.
            unsafe {
                let mut acc = [[_mm512_setzero_ps(); 3]; R];
                for (k, b) in p.iter().enumerate() {
                    let xs = b.raw.values.as_chunks::<2>().0;
                    let offsets = b.bias.as_chunks::<2>().0;
                    let bytes: [_; 3] =
                        core::array::from_fn(|j| _mm512_loadu_si512(xs[j].as_ptr().cast()));
                    let bias: [_; 3] =
                        core::array::from_fn(|j| _mm512_loadu_si512(offsets[j].as_ptr().cast()));
                    let dx: [_; 3] = core::array::from_fn(|j| b.raw.pair(j));
                    for (r, v) in acc.iter_mut().enumerate() {
                        let a = tile.get_unchecked(r * p.len() + k);
                        let scale = _mm512_set1_ps(_mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(
                            u16::from_le_bytes(a.scale) as i32,
                        ))));
                        let row =
                            _mm512_broadcast_i64x4(_mm256_loadu_si256(a.values.as_ptr().cast()));
                        let weights = _mm512_xor_si512(row, _mm512_set1_epi8(-128));
                        for j in 0..3 {
                            let dot =
                                _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(bias[j], weights, bytes[j]));
                            v[j] = _mm512_fmadd_ps(dot, _mm512_mul_ps(scale, dx[j]), v[j]);
                        }
                    }
                }
                if PAIRED {
                    finish_pairs(acc, y);
                } else {
                    *y = reduce_pairs(acc);
                }
            }
        }
        apply_corrected::<2>(rows.remainder(), p, tail)
    }

    #[cfg(target_arch = "x86_64")]
    pub fn apply512(w: &[Block], p: &[Six], out: &mut [[f32; 6]]) -> bool {
        apply512_rows::<1>(w, p, out)
    }

    #[cfg(target_arch = "x86_64")]
    pub fn apply512_rows<const R: usize>(w: &[Block], p: &[Six], out: &mut [[f32; 6]]) -> bool {
        apply_zmm::<R>(w, p, out)
    }
    /// Four packed weight rows with two-row reductions. For the short-width
    /// calibration path only. The remaining rows use the ordinary kernel.
    #[cfg(target_arch = "x86_64")]
    pub fn apply512_pairs(w: &[Block], p: &[Six], out: &mut [[f32; 6]]) -> bool {
        if p.is_empty() || p.len().checked_mul(out.len()) != Some(w.len()) {
            return false;
        }
        let (tiles, tail) = out.as_chunks_mut::<4>();
        if tiles.is_empty() {
            return apply512(w, p, tail);
        }
        let mut rows = w.chunks_exact(p.len() * 4);
        for (r, y) in rows.by_ref().zip(tiles) {
            finish_pairs(accumulate512::<4>(r, p), y);
        }
        apply512(rows.remainder(), p, tail)
    }
    #[cfg(target_arch = "x86_64")]
    pub fn apply_corrected<const R: usize>(
        w: &[Block],
        p: &[Corrected],
        out: &mut [[f32; 6]],
    ) -> bool {
        apply_zmm::<R>(w, p, out)
    }
    #[cfg(target_arch = "x86_64")]
    fn apply_zmm<const R: usize>(w: &[Block], p: &[impl Columns], out: &mut [[f32; 6]]) -> bool {
        if !(1..=4).contains(&R) || p.is_empty() || p.len().checked_mul(out.len()) != Some(w.len())
        {
            return false;
        }
        let (tiles, tail) = out.as_chunks_mut::<R>();
        let mut rows = w.chunks_exact(p.len() * R);
        for (r, y) in rows.by_ref().zip(tiles) {
            *y = reduce_pairs(accumulate512::<R>(r, p));
        }
        for (r, y) in rows.remainder().chunks_exact(p.len()).zip(tail) {
            *y = reduce_pairs(accumulate512::<1>(r, p))[0];
        }
        true
    }
    // Reuse input loads and FP32 scale broadcasts across adjacent output rows.
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn tile<const R: usize, const N: usize>(w: &[Block], p: &[Tile<N>]) -> [[f32; N]; R] {
        use core::arch::x86_64::*;
        unsafe {
            let mut acc = [[_mm256_setzero_ps(); N]; R];
            for (k, b) in p.iter().enumerate() {
                let mut wt = [_mm256_setzero_si256(); R];
                let mut corr = wt;
                let mut factors = [0.; R];
                for r in 0..R {
                    // Caller passes R rows of exactly p.len() blocks each.
                    let a = w.get_unchecked(r * p.len() + k);
                    factors[r] = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(
                        u16::from_le_bytes(a.scale) as i32,
                    )));
                    wt[r] = _mm256_loadu_si256(a.values.as_ptr().cast());
                    corr[r] = _mm256_sub_epi32(
                        _mm256_setzero_si256(),
                        _mm256_dpbusd_epi32(_mm256_setzero_si256(), _mm256_set1_epi8(-128), wt[r]),
                    );
                }
                for j in 0..N {
                    let u = _mm256_load_si256(b.values[j].as_ptr().cast());
                    let scale = _mm256_set1_ps(b.scales[j]);
                    for r in 0..R {
                        let dot = _mm256_cvtepi32_ps(_mm256_dpbusd_epi32(corr[r], u, wt[r]));
                        let s = _mm256_mul_ps(scale, _mm256_set1_ps(factors[r]));
                        acc[r][j] = _mm256_fmadd_ps(dot, s, acc[r][j]);
                    }
                }
            }
            acc.map(|row| {
                row.map(|v| {
                    let a = _mm_add_ps(_mm256_extractf128_ps::<1>(v), _mm256_castps256_ps128(v));
                    let b = _mm_add_ps(a, _mm_movehl_ps(a, a));
                    _mm_cvtss_f32(_mm_add_ss(b, _mm_movehdup_ps(b)))
                })
            })
        }
    }

    #[cfg(target_arch = "x86_64")]
    pub fn apply_rows<const R: usize>(w: &[Block], p: &[Six], out: &mut [[f32; 6]]) -> bool {
        apply_columns::<R, 6>(w, p, out)
    }
    // Keep the even/odd reduction order of rows_impl for greedy parity.
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn tile<const R: usize, const N: usize>(w: &[Block], p: &[Tile<N>]) -> [[f32; N]; R] {
        use core::arch::aarch64::*;
        // SAFETY: apply_prefix checks the shape and supplies R complete rows.
        unsafe {
            let mut sums = [[[vdupq_n_f32(0.); N]; R]; 2];
            let mut add = |k: usize, b: &Tile<N>, lane: usize| {
                for r in 0..R {
                    let a = w.get_unchecked(r * p.len() + k);
                    let d = native_scale(a);
                    for j in 0..N {
                        let dot = vcvtq_f32_s32(partial_bytes(&a.values, &b.values[j]));
                        sums[lane][r][j] = vfmaq_n_f32(sums[lane][r][j], dot, d * b.scales[j]);
                    }
                }
            };
            let mut pairs = p.chunks_exact(2);
            for (i, pair) in pairs.by_ref().enumerate() {
                add(2 * i, &pair[0], 0);
                add(2 * i + 1, &pair[1], 1);
            }
            if let [last] = pairs.remainder() {
                add(p.len() - 1, last, 0);
            }
            core::array::from_fn(|r| {
                core::array::from_fn(|j| vaddvq_f32(sums[0][r][j]) + vaddvq_f32(sums[1][r][j]))
            })
        }
    }

    /// Store only the live columns, preserving unscored journal entries.
    pub fn apply_prefix<const N: usize>(
        w: &[Block],
        p: &[Tile<N>],
        out: &mut [[f32; 6]],
    ) -> bool {
        if !(2..=5).contains(&N)
            || p.is_empty()
            || p.len().checked_mul(out.len()) != Some(w.len())
        {
            return false;
        }
        let (rows, tail) = out.as_chunks_mut::<2>();
        let mut weights = w.chunks_exact(2 * p.len());
        for (r, y) in weights.by_ref().zip(rows) {
            for (dst, src) in y.iter_mut().zip(tile::<2, N>(r, p)) {
                dst[..N].copy_from_slice(&src);
            }
        }
        if let [dst] = tail {
            dst[..N].copy_from_slice(&tile::<1, N>(weights.remainder(), p)[0]);
        }
        true
    }

    #[cfg(target_arch = "x86_64")]
    pub fn apply_columns<const R: usize, const N: usize>(
        w: &[Block],
        p: &[Tile<N>],
        out: &mut [[f32; N]],
    ) -> bool {
        if !(2..=6).contains(&N)
            || !matches!(R, 2 | 3)
            || p.is_empty()
            || p.len().checked_mul(out.len()) != Some(w.len())
        {
            return false;
        }
        let (rows, tail) = out.as_chunks_mut::<R>();
        let mut weights = w.chunks_exact(R * p.len());
        for (r, y) in weights.by_ref().zip(rows) {
            *y = tile::<R, N>(r, p);
        }
        for (r, y) in weights.remainder().chunks_exact(p.len()).zip(tail) {
            *y = tile::<1, N>(r, p)[0];
        }
        true
    }
    pub fn apply(w: &[Block], p: &[Six], out: &mut [[f32; 6]]) -> bool {
        if p.is_empty() || p.len().checked_mul(out.len()) != Some(w.len()) {
            return false;
        }
        for (r, y) in w.chunks_exact(p.len()).zip(out) {
            *y = dot(r, p)
        }
        true
    }
}

/// Reverse the dot product so the existing SIMD kernel broadcasts one
/// weight block across six independent accumulators. No repack required.
pub fn matvec6(matrix: &[Block], inputs: &[Block], out: &mut [[f32; 6]]) -> bool {
    matvec_columns(matrix, inputs, out)
}

/// Project only the five unknown positions in a DFlash verification group.
pub fn matvec5(matrix: &[Block], inputs: &[Block], out: &mut [[f32; 5]]) -> bool {
    matvec_columns(matrix, inputs, out)
}

/// Project N contiguous inputs in one pass over the weight rows.
pub fn matvec_columns<const N: usize>(
    matrix: &[Block],
    inputs: &[Block],
    out: &mut [[f32; N]],
) -> bool {
    matvec_prefix::<N, N>(matrix, inputs, out)
}

/// Project four [token, residual] streams with a shared 2048-wide token.
/// Refuse unequal token halves before writing any output.
pub fn mtp_projection(matrix: &[Block], inputs: &[Block], out: &mut [[f32; 4]]) -> bool {
    if inputs.len() != 512 || out.len().checked_mul(128) != Some(matrix.len())
        || inputs.chunks_exact(128).skip(1).any(|x| x[..64] != inputs[..64])
    {
        return false;
    }
    for (w, dst) in matrix.chunks_exact(128).zip(out) {
        rows_impl::<4, _, false, true>(inputs, w, dst, &[]);
    }
    true
}

/// One scale conversion per activation block, shared across all workers.
/// GDN uses 64 blocks per input row and 128 per output row. Mixers use 256.
pub struct PrefixPair<'a, const B: usize> {
    inputs: &'a [[Block; B]; 2],
    scales: [[f32; B]; 2],
}

impl<'a, const B: usize> PrefixPair<'a, B> {
    pub fn prepare(inputs: &'a [Block]) -> Option<Self> {
        if !matches!(B, 64 | 128 | 256) || inputs.len() != 2 * B {
            return None;
        }
        let inputs: &[[Block; B]; 2] = inputs.as_chunks::<B>().0.try_into().ok()?;
        let scales = inputs.each_ref().map(|row| core::array::from_fn(|i| row[i].factor()));
        Some(Self { inputs, scales })
    }

    pub fn project<const N: usize>(matrix: &[Block], prepared: &[Self], out: &mut [[f32; N]]) -> bool {
        if N < 2 {
            return false;
        }
        let [pair] = prepared else { return false };
        let (rows, tail) = matrix.as_chunks::<B>();
        if !tail.is_empty() || rows.len() != out.len() {
            return false;
        }
        for (w, dst) in rows.iter().zip(out) {
            rows_impl::<2, _, true, false>(
                pair.inputs.as_flattened(), w, &mut dst[..2], pair.scales.as_flattened(),
            );
        }
        true
    }
}

/// Share activation scales across vocabulary tiles after speculative rejection.
pub struct RejectInputs<'a> {
    x: &'a [Block],
    scales: [f32; 5 * 64],
}

impl<'a> RejectInputs<'a> {
    pub fn prepare(x: &'a [Block]) -> Option<Self> {
        if !x.len().is_multiple_of(64) || !(128..=320).contains(&x.len()) {
            return None;
        }
        let mut scales = [0.; 5 * 64];
        for (s, b) in scales.iter_mut().zip(x) {
            *s = b.factor();
        }
        Some(Self { x, scales })
    }

    pub fn project<const N: usize>(&self, matrix: &[Block], out: &mut [[f32; N]]) -> bool {
        if !(2..=5).contains(&N) || N * 64 > self.x.len()
            || out.len().checked_mul(64) != Some(matrix.len())
        {
            return false;
        }
        for (w, dst) in matrix.chunks_exact(64).zip(out) {
            rows_impl::<N, _, true, false>(&self.x[..64 * N], w, dst, &self.scales[..64 * N]);
        }
        true
    }
}

/// Decode activation scales once per worker chunk. Keep both 34-byte Q8
/// streams in their original layout and retain the usual reduction order.
pub fn scaled_prefix<const N: usize>(
    matrix: &[Block],
    inputs: &[Block],
    out: &mut [[f32; 6]],
) -> bool {
    if !matches!(N, 2 | 3) || inputs.is_empty() || inputs.len() % N != 0 {
        return false;
    }
    let width = inputs.len() / N;
    if width.checked_mul(out.len()) != Some(matrix.len()) {
        return false;
    }
    if width > 128 {
        return matvec_prefix::<N, 6>(matrix, inputs, out);
    }
    let mut scales = [0.; 3 * 128];
    for (s, b) in scales.iter_mut().zip(inputs) {
        *s = b.factor();
    }
    for (w, dst) in matrix.chunks_exact(width).zip(out) {
        rows_impl::<N, _, true, false>(inputs, w, &mut dst[..N], &scales[..inputs.len()]);
    }
    true
}

/// Write only the first N columns, leaving journal padding untouched.
pub fn matvec_prefix<const N: usize, const STRIDE: usize>(
    matrix: &[Block],
    inputs: &[Block],
    out: &mut [[f32; STRIDE]],
) -> bool {
    if N == 0 || N > STRIDE {
        return false;
    }
    let n = inputs.len() / N;
    if n == 0 || inputs.len() != N * n || n.checked_mul(out.len()) != Some(matrix.len()) {
        return false;
    }
    for (w, dst) in matrix.chunks_exact(n).zip(out) {
        rows::<N>(inputs, w, &mut dst[..N]);
    }
    true
}

// Keep the raw GGUF layout and the original reduction order. Qwen4 GDN
// has 64 Q8 blocks per input row and 128 per output projection row.
pub fn pair_prefix_fixed(matrix: &[Block], inputs: &[Block], out: &mut [[f32; 6]]) -> bool {
    #[inline(always)]
    fn project<const B: usize>(matrix: &[Block], inputs: &[Block], out: &mut [[f32; 6]]) -> bool {
        let (weights, tail) = matrix.as_chunks::<B>();
        if !tail.is_empty() || weights.len() != out.len() || inputs.len() != 2 * B {
            return false;
        }
        for (row, dst) in weights.iter().zip(out) {
            rows::<2>(inputs, row, &mut dst[..2]);
        }
        true
    }
    match inputs.len() {
        128 => project::<64>(matrix, inputs, out),
        256 => project::<128>(matrix, inputs, out),
        _ => matvec_prefix::<2, 6>(matrix, inputs, out),
    }
}

#[test]
fn fixed_pair_matches_dynamic_projection() {
    extern crate std;
    for width in [5, 64, 128, 256] {
        let blocks: std::vec::Vec<_> = (0..9 * width)
            .map(|i| Block {
                scale: (0x3000 + (i % 1024) as u16).to_le_bytes(),
                values: core::array::from_fn(|k| (i * 37 + k * 13) as i8),
            })
            .collect();
        let (x, w) = blocks.split_at(2 * width);
        let mut expected = [[17.; 6]; 7];
        let mut actual = expected;
        assert!(matvec_prefix::<2, 6>(w, x, &mut expected));
        assert!(!pair_prefix_fixed(&w[1..], x, &mut actual));
        assert!(!pair_prefix_fixed(&w[width..], x, &mut actual));
        assert_eq!(actual, [[17.; 6]; 7]);
        fn check<const B: usize>(w: &[Block], x: &[Block], expected: [[f32; 6]; 7]) {
            assert!(PrefixPair::<B>::prepare(&x[1..]).is_none());
            let pair = [PrefixPair::<B>::prepare(x).unwrap()];
            let mut rows = [[17.; 6]; 7];
            assert!(!PrefixPair::project(&w[1..], &pair, &mut rows));
            assert!(!PrefixPair::project(&w[B..], &pair, &mut rows));
            assert_eq!(rows, [[17.; 6]; 7]);
            assert!(PrefixPair::project(w, &pair, &mut rows));
            let mut compact = [[0.; 2]; 7];
            assert!(PrefixPair::project(w, &pair, &mut compact));
            assert_eq!(compact.map(|r| r.map(f32::to_bits)),
                       expected.map(|r| [r[0].to_bits(), r[1].to_bits()]));
            assert_eq!(rows.map(|r| r.map(f32::to_bits)), expected.map(|r| r.map(f32::to_bits)));
        }
        match width {
            64 => check::<64>(w, x, expected),
            128 => check::<128>(w, x, expected),
            256 => check::<256>(w, x, expected),
            _ => assert!(PrefixPair::<5>::prepare(x).is_none()),
        }
        assert!(pair_prefix_fixed(w, x, &mut actual));
        assert_eq!(actual.map(|r| r.map(f32::to_bits)), expected.map(|r| r.map(f32::to_bits)));
    }
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512vnni",
    target_feature = "avx512vl",
    target_feature = "f16c",
    target_feature = "fma"
))]
pub struct UnrolledPair<const EXPANDED: bool = false> {
    n: usize,
    scales: [[i16; 8]; 64],
    bytes: [[[[i8; 32]; 2]; 2]; 64],
}

// Prepare both columns once before splitting the output across workers.
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512vnni",
    target_feature = "avx512vl",
    target_feature = "f16c",
    target_feature = "fma"
))]
pub fn prepare_pair(inputs: &[Block]) -> Option<UnrolledPair> {
    prepare_pair_scales::<false>(inputs)
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512vnni",
    target_feature = "avx512vl",
    target_feature = "f16c",
    target_feature = "fma"
))]
pub fn prepare_pair_scales<const EXPANDED: bool>(
    inputs: &[Block],
) -> Option<UnrolledPair<EXPANDED>> {
    let n = inputs.len() / 2;
    if n == 0 || inputs.len() != 2 * n || n % 2 != 0 || n > 128 {
        return None;
    }
    let (a, b) = inputs.split_at(n);
    let half = |x: &Block| i16::from_le_bytes(x.scale);
    let mut packed = UnrolledPair {
        n,
        scales: [[0; 8]; 64],
        bytes: [[[[0; 32]; 2]; 2]; 64],
    };
    let halves = &mut packed.scales[..n / 2];
    let bytes = &mut packed.bytes[..n / 2];
    for (k, (h, pair)) in halves.iter_mut().zip(bytes.iter_mut()).enumerate() {
        let i = k * 2;
        *h = if EXPANDED {
            let factors = [
                a[i].factor(),
                b[i].factor(),
                a[i + 1].factor(),
                b[i + 1].factor(),
            ];
            // Both layouts occupy 16 bytes. Keep the layout in the type.
            unsafe { core::mem::transmute::<[f32; 4], [i16; 8]>(factors) }
        } else {
            [
                half(&a[i]),
                half(&b[i]),
                0,
                0,
                half(&a[i + 1]),
                half(&b[i + 1]),
                0,
                0,
            ]
        };
        for (offset, values) in pair.iter_mut().enumerate() {
            *values = [&a[i + offset], &b[i + offset]].map(|x| x.values.map(|q| q ^ -128));
        }
    }
    Some(packed)
}

// Convert two consecutive triples of half scales with one F16C instruction.
// Keep each column's FMA chain in the original block order.
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512vnni",
    target_feature = "avx512vl",
    target_feature = "f16c",
    target_feature = "fma"
))]
pub fn unrolled_prefix<const STRIDE: usize>(
    matrix: &[Block],
    inputs: &[UnrolledPair],
    out: &mut [[f32; STRIDE]],
) -> bool {
    pair_scale_prefix::<STRIDE, false>(matrix, inputs, out)
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512vnni",
    target_feature = "avx512vl",
    target_feature = "f16c",
    target_feature = "fma"
))]
pub fn pair_scale_prefix<const STRIDE: usize, const EXPANDED: bool>(
    matrix: &[Block],
    inputs: &[UnrolledPair<EXPANDED>],
    out: &mut [[f32; STRIDE]],
) -> bool {
    pair_scale_impl::<STRIDE, EXPANDED, false>(matrix, inputs, out)
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512vnni",
    target_feature = "avx512vl",
    target_feature = "f16c",
    target_feature = "fma"
))]
pub fn pair_scale_zmm<const STRIDE: usize>(
    matrix: &[Block],
    inputs: &[UnrolledPair<true>],
    out: &mut [[f32; STRIDE]],
) -> bool {
    pair_scale_impl::<STRIDE, true, true>(matrix, inputs, out)
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512vnni",
    target_feature = "avx512vl",
    target_feature = "f16c",
    target_feature = "fma"
))]
pub fn pair_scale_impl<const STRIDE: usize, const EXPANDED: bool, const ZMM: bool>(
    matrix: &[Block],
    inputs: &[UnrolledPair<EXPANDED>],
    out: &mut [[f32; STRIDE]],
) -> bool {
    if STRIDE < 2 {
        return false;
    }
    use core::arch::x86_64::*;
    let [packed] = inputs else { return false };
    let n = packed.n;
    if n.checked_mul(out.len()) != Some(matrix.len()) {
        return false;
    }
    let half = |x: &Block| i16::from_le_bytes(x.scale);
    let halves = &packed.scales[..n / 2];
    let bytes = &packed.bytes[..n / 2];
    for (row, dst) in matrix.chunks_exact(n).zip(out) {
        // Every pair has eight half scales and four complete byte vectors.
        // Unaligned loads read exactly the corresponding array sizes.
        unsafe {
            let mut acc = [_mm256_setzero_ps(); 2];
            let zero = _mm512_setzero_si512();
            let mut both = _mm512_setzero_ps();
            for ((w, h), pair) in row.chunks_exact(2).zip(halves.iter()).zip(bytes.iter()) {
                let h = _mm_loadu_si128(h.as_ptr().cast());
                let factors = if EXPANDED {
                    // Convert [w0,w0,w1,w1] together, then multiply by [a0,b0,a1,b1].
                    let x = _mm_cvtsi32_si128(half(&w[0]) as u16 as i32);
                    let x = _mm_insert_epi16::<1>(x, half(&w[1]) as i32);
                    let scales = _mm_cvtph_ps(_mm_unpacklo_epi16(x, x));
                    _mm256_castps128_ps256(_mm_mul_ps(scales, _mm_castsi128_ps(h)))
                } else {
                    let h = _mm_insert_epi16::<2>(h, half(&w[0]) as i32);
                    let h = _mm_insert_epi16::<6>(h, half(&w[1]) as i32);
                    let scales = _mm256_cvtph_ps(h);
                    _mm256_mul_ps(scales, _mm256_permute_ps::<0xaa>(scales))
                };
                for k in 0..2 {
                    let v = _mm256_loadu_si256(w[k].values.as_ptr().cast());
                    if ZMM {
                        // Low and high halves evaluate the two positions in the
                        // same block order. pair[k] contains two adjacent 32-byte arrays.
                        let weights = _mm512_broadcast_i64x4(v);
                        let u = _mm512_loadu_si512(pair[k].as_ptr().cast());
                        let bias = _mm512_dpbusd_epi32(zero, _mm512_set1_epi8(-128), weights);
                        let dot = _mm512_dpbusd_epi32(_mm512_sub_epi32(zero, bias), u, weights);
                        let indices = if k == 0 {
                            _mm512_mask_blend_epi32(0xff00, zero, _mm512_set1_epi32(1))
                        } else {
                            _mm512_mask_blend_epi32(0xff00, _mm512_set1_epi32(2), _mm512_set1_epi32(3))
                        };
                        let f = _mm512_permutexvar_ps(indices, _mm512_castps256_ps512(factors));
                        both = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dot), f, both);
                        continue;
                    }
                    let correction = w[k].bias(v);
                    for (i, block) in pair[k].iter().enumerate() {
                        let u = _mm256_loadu_si256(block.as_ptr().cast());
                        let dot = _mm256_cvtepi32_ps(_mm256_dpbusd_epi32(correction, u, v));
                        let f = _mm256_permutevar8x32_ps(
                            factors,
                            _mm256_set1_epi32(
                                (if EXPANDED { 2 * k + i } else { 4 * k + i }) as i32,
                            ),
                        );
                        acc[i] = _mm256_fmadd_ps(dot, f, acc[i]);
                    }
                }
            }
            if ZMM {
                acc = [
                    _mm512_castps512_ps256(both),
                    _mm256_castsi256_ps(_mm512_extracti64x4_epi64::<1>(_mm512_castps_si512(both))),
                ];
            }
            for (v, y) in acc.into_iter().zip(dst) {
                let a = _mm_add_ps(_mm256_extractf128_ps::<1>(v), _mm256_castps256_ps128(v));
                let b = _mm_add_ps(a, _mm_movehl_ps(a, a));
                *y = _mm_cvtss_f32(_mm_add_ss(b, _mm_movehdup_ps(b)));
            }
        }
    }
    true
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512vnni",
    target_feature = "avx512vl",
    target_feature = "f16c",
    target_feature = "fma"
))]
#[test]
fn expanded_pair_matches_dynamic_projection() {
    extern crate std;
    for width in [2, 64, 128] {
        let blocks: std::vec::Vec<_> = (0..9 * width)
            .map(|i| Block {
                scale: [1u16, 0x8001, 0, 0xb500, 0x3001, 0x2fff, 0x3456][i % 7].to_le_bytes(),
                values: core::array::from_fn(|k| (i * 37 + k * 13) as i8),
            })
            .collect();
        let (x, w) = blocks.split_at(2 * width);
        assert!(prepare_pair_scales::<true>(&x[2..]).is_none());
        let pair = [prepare_pair_scales::<true>(x).unwrap()];
        let mut expected = [[17.; 6]; 7];
        let mut actual = expected;
        assert!(matvec_prefix::<2, 6>(w, x, &mut expected));
        assert!(!pair_scale_zmm(&w[1..], &pair, &mut actual));
        assert_eq!(actual, [[17.; 6]; 7]);
        assert!(pair_scale_zmm(w, &pair, &mut actual));
        assert_eq!(
            actual.map(|r| r.map(f32::to_bits)),
            expected.map(|r| r.map(f32::to_bits))
        );
        actual = [[17.; 6]; 7];
        assert!(!pair_scale_prefix(&w[1..], &pair, &mut actual));
        assert_eq!(actual, [[17.; 6]; 7]);
        assert!(pair_scale_prefix(w, &pair, &mut actual));
        assert_eq!(
            actual.map(|r| r.map(f32::to_bits)),
            expected.map(|r| r.map(f32::to_bits))
        );
    }
}

// Use unsigned |weight| and move its sign onto the signed activation.
// A weight of -128 becomes unsigned 128. Negating an activation of -128
// would overflow, so use the correction-based path for those inputs.
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512vnni",
    target_feature = "avx512vl",
    target_feature = "f16c",
    target_feature = "fma"
))]
pub fn pair_prefix_sign(matrix: &[Block], inputs: &[Block], out: &mut [[f32; 6]]) -> bool {
    use core::arch::x86_64::*;
    let n = inputs.len() / 2;
    if n == 0 || inputs.len() != 2 * n || n.checked_mul(out.len()) != Some(matrix.len()) {
        return false;
    }
    if inputs.iter().any(|x| x.values.contains(&i8::MIN)) {
        return matvec_prefix::<2, 6>(matrix, inputs, out);
    }
    let (a, b) = inputs.split_at(n);
    // SAFETY: every unaligned load covers a full 32-byte values field.
    unsafe {
        for (row, dst) in matrix.chunks_exact(n).zip(out) {
            let mut acc = [_mm256_setzero_ps(); 2];
            for ((w, xa), xb) in row.iter().zip(a).zip(b) {
                let sign = _mm256_loadu_si256(w.values.as_ptr().cast());
                let mag = _mm256_abs_epi8(sign);
                let scale = w.factor();
                for (sum, x) in acc.iter_mut().zip([xa, xb]) {
                    let v = _mm256_sign_epi8(_mm256_loadu_si256(x.values.as_ptr().cast()), sign);
                    let dot =
                        _mm256_cvtepi32_ps(_mm256_dpbusd_epi32(_mm256_setzero_si256(), mag, v));
                    *sum = _mm256_fmadd_ps(dot, _mm256_set1_ps(scale * x.factor()), *sum);
                }
            }
            for (y, v) in dst.iter_mut().zip(acc) {
                let a = _mm_add_ps(_mm256_extractf128_ps::<1>(v), _mm256_castps256_ps128(v));
                let b = _mm_add_ps(a, _mm_movehl_ps(a, a));
                *y = _mm_cvtss_f32(_mm_add_ss(b, _mm_movehdup_ps(b)));
            }
        }
    }
    true
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512vnni",
    target_feature = "avx512vl",
    target_feature = "f16c",
    target_feature = "fma"
))]
pub fn pair_prefix_prefetch(matrix: &[Block], inputs: &[Block], out: &mut [[f32; 6]]) -> bool {
    let n = inputs.len() / 2;
    if n == 0 || inputs.len() != 2 * n || n.checked_mul(out.len()) != Some(matrix.len()) {
        return false;
    }
    // Stay within this worker's tile. The last row has no lookahead.
    let mut rows = matrix.chunks_exact(n).peekable();
    for dst in out {
        let row = rows.next().unwrap();
        rows_vnni::<2, _, false, false>(inputs, row, &mut dst[..2], &[], rows.peek().copied());
    }
    true
}

// Two consecutive positions share every Q8 weight. Reuse both activation
// loads and fp16 conversions across R rows without packing either operand.
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512vnni",
    target_feature = "avx512vl",
    target_feature = "f16c",
    target_feature = "fma"
))]
pub fn pair_prefix_rows<const R: usize>(
    matrix: &[Block],
    inputs: &[Block],
    out: &mut [[f32; 6]],
) -> bool {
    pair_rows_impl::<R, false>(matrix, inputs, out)
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512vnni",
    target_feature = "avx512vl",
    target_feature = "f16c",
    target_feature = "fma"
))]
pub fn pair_prefix_sign_rows<const R: usize>(
    matrix: &[Block],
    inputs: &[Block],
    out: &mut [[f32; 6]],
) -> bool {
    pair_rows_impl::<R, true>(matrix, inputs, out)
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512vnni",
    target_feature = "avx512vl",
    target_feature = "f16c",
    target_feature = "fma"
))]
/// Two adjacent output rows per ZMM. Keep each half in the same
/// eight-lane accumulation order as the original two-column projection.
pub fn pair_prefix_wide(matrix: &[Block], inputs: &[Block], out: &mut [[f32; 6]]) -> bool {
    use core::arch::x86_64::*;
    let n = inputs.len() / 2;
    if n == 0 || inputs.len() != 2 * n || n.checked_mul(out.len()) != Some(matrix.len()) {
        return false;
    }
    let (a, b) = inputs.split_at(n);
    let mut rows = out.chunks_exact_mut(2);
    let mut weights = matrix;
    for dst in rows.by_ref() {
        let (tile, rest) = weights.split_at(2 * n);
        weights = rest;
        let (lo, hi) = tile.split_at(n);
        // SAFETY: each unaligned load reads one complete 32-byte values field.
        unsafe {
            let mut acc = [_mm512_setzero_ps(); 2];
            let bias = _mm512_set1_epi8(-128);
            let zero = _mm512_setzero_si512();
            for ((l, h), (x, y)) in lo.iter().zip(hi).zip(a.iter().zip(b)) {
                let load = |v: &Block| _mm256_loadu_si256(v.values.as_ptr().cast());
                let w = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(load(l)), load(h));
                let correction = _mm512_sub_epi32(zero, _mm512_dpbusd_epi32(zero, bias, w));
                let scales = _mm512_mask_blend_ps(
                    0xff00,
                    _mm512_set1_ps(l.factor()),
                    _mm512_set1_ps(h.factor()),
                );
                for (v, sum) in [x, y].into_iter().zip(&mut acc) {
                    let bytes = _mm512_xor_si512(_mm512_broadcast_i64x4(load(v)), bias);
                    let dot = _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(correction, bytes, w));
                    let d = _mm512_mul_ps(scales, _mm512_set1_ps(v.factor()));
                    *sum = _mm512_fmadd_ps(dot, d, *sum);
                }
            }
            for (c, sum) in acc.into_iter().enumerate() {
                let halves = [
                    _mm512_castps512_ps256(sum),
                    _mm256_castsi256_ps(_mm512_extracti64x4_epi64::<1>(_mm512_castps_si512(sum))),
                ];
                for (d, v) in dst.iter_mut().zip(halves) {
                    let a = _mm_add_ps(_mm256_extractf128_ps::<1>(v), _mm256_castps256_ps128(v));
                    let b = _mm_add_ps(a, _mm_movehl_ps(a, a));
                    d[c] = _mm_cvtss_f32(_mm_add_ss(b, _mm_movehdup_ps(b)));
                }
            }
        }
    }
    matvec_prefix::<2, 6>(weights, inputs, rows.into_remainder())
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512vnni",
    target_feature = "avx512vl",
    target_feature = "f16c",
    target_feature = "fma"
))]
fn pair_rows_impl<const R: usize, const SIGN: bool>(
    matrix: &[Block],
    inputs: &[Block],
    out: &mut [[f32; 6]],
) -> bool {
    use core::arch::x86_64::*;
    const { assert!(R == 2 || R == 4) }
    let n = inputs.len() / 2;
    if n == 0 || inputs.len() != 2 * n || n.checked_mul(out.len()) != Some(matrix.len()) {
        return false;
    }
    if SIGN && inputs.iter().any(|x| x.values.contains(&i8::MIN)) {
        return matvec_prefix::<2, 6>(matrix, inputs, out);
    }
    let (a, b) = inputs.split_at(n);
    let mut rows = out.chunks_exact_mut(R);
    let mut weights = matrix;
    for dst in rows.by_ref() {
        let (tile, rest) = weights.split_at(R * n);
        weights = rest;
        // SAFETY: tile has R complete rows of n blocks. Both inputs have
        // n blocks and all byte loads cover exactly one 32-byte values field.
        unsafe {
            let mut acc = [[_mm256_setzero_ps(); 2]; R];
            for (k, (x, y)) in a.iter().zip(b).enumerate() {
                let xv = [x, y].map(|v| {
                    let v = _mm256_loadu_si256(v.values.as_ptr().cast());
                    if SIGN {
                        v
                    } else {
                        _mm256_xor_si256(v, _mm256_set1_epi8(-128))
                    }
                });
                let dx = [x.factor(), y.factor()];
                for r in 0..R {
                    let w = tile.get_unchecked(r * n + k);
                    let v = _mm256_loadu_si256(w.values.as_ptr().cast());
                    let correction = if SIGN {
                        _mm256_setzero_si256()
                    } else {
                        w.bias(v)
                    };
                    let rhs = if SIGN { _mm256_abs_epi8(v) } else { v };
                    let scale = w.factor();
                    for c in 0..2 {
                        let (u, signed) = if SIGN {
                            (rhs, _mm256_sign_epi8(xv[c], v))
                        } else {
                            (xv[c], rhs)
                        };
                        let dot = _mm256_cvtepi32_ps(_mm256_dpbusd_epi32(correction, u, signed));
                        acc[r][c] = _mm256_fmadd_ps(dot, _mm256_set1_ps(scale * dx[c]), acc[r][c]);
                    }
                }
            }
            for (d, row) in dst.iter_mut().zip(acc) {
                for (val, v) in d.iter_mut().zip(row) {
                    let a = _mm_add_ps(_mm256_extractf128_ps::<1>(v), _mm256_castps256_ps128(v));
                    let b = _mm_add_ps(a, _mm_movehl_ps(a, a));
                    *val = _mm_cvtss_f32(_mm_add_ss(b, _mm_movehdup_ps(b)));
                }
            }
        }
    }
    matvec_prefix::<2, 6>(weights, inputs, rows.into_remainder())
}

/// # Safety
/// Caller supplies contiguous matrix (n * blocks), vector (blocks) and
/// exclusive output (n). All sizes are nonzero and fit in isize bytes.
#[no_mangle]
pub unsafe extern "C" fn qrox_rust_q8(
    w: *const Block,
    x: *const Block,
    y: *mut f32,
    n: usize,
    blocks: usize,
) {
    use core::slice::*;
    matvec(
        from_raw_parts(w, n * blocks),
        from_raw_parts(x, blocks),
        from_raw_parts_mut(y, n),
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn packed_vnni_bias_matches_signed_dot() {
        for seed in 0..256 {
            let x = core::array::from_fn(|i| (seed + i * 73) as i8);
            for (lane, bias) in lane_correction(&x).into_iter().enumerate() {
                for value in -128..=127 {
                    let mut signed = 0;
                    let mut corrected = bias;
                    for j in 0..4 {
                        let w = (value + j as i32 * 37) as i8;
                        let v = x[4 * lane + j] as i32;
                        signed += w as i32 * v;
                        corrected += ((w as u8) ^ 128) as i32 * v;
                    }
                    assert_eq!(signed, corrected);
                }
            }
        }
    }
    #[test]
    fn shared_token_projection_is_bit_exact() {
        fn block(i: usize) -> Block {
            Block {
                scale: (0x1800 + (i * 53 % 4096) as u16).to_le_bytes(),
                values: core::array::from_fn(|j| ((i * 71 + j * 29 + i * j) ^ (i >> 3)) as i8),
            }
        }
        let weights: [_; 128 * 37] = core::array::from_fn(block);
        let mut x: [_; 512] = core::array::from_fn(block);
        for i in 1..4 {
            x.copy_within(..64, i * 128);
        }
        let mut original = [[0.; 4]; 37];
        let mut shared = original;
        assert!(matvec_columns(&weights, &x, &mut original));
        assert!(mtp_projection(&weights, &x, &mut shared));
        assert_eq!(original.map(|v| v.map(f32::to_bits)), shared.map(|v| v.map(f32::to_bits)));
        x[447].values[31] ^= 1;
        assert!(!mtp_projection(&weights, &x, &mut shared));
        assert!(!mtp_projection(&weights, &x[..511], &mut shared));
        assert!(!mtp_projection(&weights[1..], &x, &mut shared));
    }

    #[test]
    fn dot_extremes_and_tails() {
        let mut seed = 31337u32;
        let mut data = [Block {
            scale: 0x3800u16.to_le_bytes(),
            values: [-128; 32],
        }; 32];
        let mut extreme = [0.; 4];
        assert!(matvec(&data[..4], &data[4..5], &mut extreme));
        assert_eq!(extreme, [131072.; 4]);
        for block in &mut data {
            for v in &mut block.values {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                *v = (seed >> 24) as i8;
            }
        }
        let mut reference = [0.; 31];
        assert!(matvec(&data[..31], &data[31..], &mut reference));
        for kernel in [
            matvec_rows::<2>,
            matvec_rows::<8>,
            matvec_rows::<12>,
            matvec_rows::<16>,
        ] {
            let mut got = [f32::NAN; 31];
            assert!(!kernel(&data, &data[31..], &mut got));
            assert!(got.iter().all(|v| v.is_nan()));
            assert!(kernel(&data[..31], &data[31..], &mut got));
            assert_eq!(reference.map(f32::to_bits), got.map(f32::to_bits));
        }
        let mut out = [0.; 7];
        let x = &data[28..];
        assert!(matvec(&data[..28], x, &mut out));
        let packed = core::array::from_fn::<_, 4, _>(|i| Single::pack(&x[i]));
        let mut got = [0.; 7];
        assert!(!single_rows::<2>(&data, &packed, &mut got));
        assert!(single_rows::<2>(&data[..28], &packed, &mut got));
        assert_eq!(out.map(f32::to_bits), got.map(f32::to_bits));
        for (w, y) in data.chunks_exact(4).zip(out) {
            assert_eq!(
                y,
                w.iter().zip(x).map(|(a, b)| scalar(a, b)).sum::<i32>() as f32 * 0.25
            );
        }
        assert!(!matvec(&data, x, &mut out));
        assert!(!matvec(&[], &[], &mut out));
    }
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
    #[test]
    fn packed_live_columns_preserve_journal() {
        extern crate std;
        fn check<const N: usize>(n: usize, rows: usize) {
            let mut state = 145u32;
            let mut block = |_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                Block {
                    scale: (0x2800 + (state >> 22) as u16).to_le_bytes(),
                    values: core::array::from_fn(|i| (state >> (i % 24)) as i8),
                }
            };
            let mut x: std::vec::Vec<_> = (0..N * n).map(&mut block).collect();
            let mut w: std::vec::Vec<_> = (0..rows * n).map(block).collect();
            x[0].values = [-128; 32];
            w[0].values = [-128; 32];
            let packed: std::vec::Vec<_> = packed::pack_columns::<N>(&x).collect();
            let mut a = std::vec![[17.; 6]; rows];
            let mut b = a.clone();
            assert!(matvec_prefix::<N, 6>(&w, &x, &mut a));
            if N <= 3 {
                let mut cached = b.clone();
                assert!(!scaled_prefix::<N>(&w[1..], &x, &mut cached));
                assert!(scaled_prefix::<N>(&w, &x, &mut cached));
                for (expected, actual) in a.iter().zip(cached) {
                    assert_eq!(expected.map(f32::to_bits), actual.map(f32::to_bits));
                }
            }
            assert!(!packed::apply_prefix::<N>(&w[1..], &packed, &mut b));
            assert!(packed::apply_prefix::<N>(&w, &packed, &mut b));
            #[cfg(target_arch = "x86_64")]
            if N == 2 {
                if let Some(prepared) = prepare_pair(&x) {
                    let p = core::slice::from_ref(&prepared);
                    let mut raw = std::vec![[17.; 6]; rows];
                    assert!(!unrolled_prefix(&w[1..], p, &mut raw));
                    assert!(!unrolled_prefix(&w, &[], &mut raw));
                    assert!(unrolled_prefix(&w, p, &mut raw));
                    let mut head = std::vec![[0.; 2]; rows];
                    assert!(!unrolled_prefix(&w, p, &mut [[0.; 1]; 1]));
                    assert!(unrolled_prefix(&w, p, &mut head));
                    for (row, pair) in a.iter().zip(head) {
                        assert_eq!([row[0], row[1]].map(f32::to_bits), pair.map(f32::to_bits));
                    }
                    for (expected, actual) in a.iter().zip(raw) {
                        assert_eq!(expected.map(f32::to_bits), actual.map(f32::to_bits));
                    }
                } else {
                    assert!(n % 2 != 0 || n > 128);
                }
                let pairs: std::vec::Vec<_> = packed::dual(&x).collect();
                let mut c = std::vec![[17.; 6]; rows];
                assert!(packed::dual_prefix_rows::<1, true>(&w, &pairs, &mut c));
                assert_eq!(a, c);
            }
            for (x, y) in a.iter().zip(b) {
                assert_eq!(x.map(f32::to_bits), y.map(f32::to_bits));
            }
        }
        for n in [1, 2, 5, 64, 128, 129, 130] {
            for rows in [1, 2, 7, 8] {
                check::<2>(n, rows);
                check::<4>(n, rows);
                check::<5>(n, rows);
            }
            check::<3>(n, 8);
        }
    }

    #[test]
    fn six_matches_independent_columns() {
        let mut seed = 41u32;
        let mut block = || {
            let mut next = || {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed >> 24) as i8
            };
            Block {
                scale: (0x2800u16 + next() as u8 as u16).to_le_bytes(),
                values: core::array::from_fn(|_| next()),
            }
        };
        let mut w: [Block; 35] = core::array::from_fn(|_| block());
        let mut x: [Block; 30] = core::array::from_fn(|_| block());
        w[0].values = [-128; 32];
        x[0].values = [-128; 32];
        let mut y = [[0.; 6]; 7];
        assert!(matvec6(&w, &x, &mut y));
        let mut padded = [[17.; 6]; 7];
        assert!(matvec_prefix::<2, 6>(&w, &x[..10], &mut padded));
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512vnni",
            target_feature = "avx512vl",
            target_feature = "f16c",
            target_feature = "fma"
        ))]
        {
            let mut safe = x;
            for block in &mut safe {
                block.values = block.values.map(|v| v.max(-127));
            }
            let mut expected = [[17.; 6]; 7];
            assert!(matvec_prefix::<2, 6>(&w, &safe[..10], &mut expected));
            extern crate std;
            let packed: std::vec::Vec<_> = packed::signed_pair(&safe[..10]).unwrap().collect();
            let mut actual = [[17.; 6]; 7];
            assert!(packed::signed_prefix(&w, &packed, &mut actual));
            assert_eq!(actual.map(|r| r.map(f32::to_bits)), expected.map(|r| r.map(f32::to_bits)));
            assert!(!packed::signed_prefix(&w[..34], &packed, &mut actual));
            assert!(packed::signed_pair(&safe[..9]).is_none());
            safe[9].values[31] = i8::MIN;
            assert!(packed::signed_pair(&safe[..10]).is_none());
            safe[9].values[31] = x[9].values[31].max(-127);
            for kernel in [
                pair_prefix_sign,
                pair_prefix_sign_rows::<2>,
                pair_prefix_sign_rows::<4>,
            ] {
                let mut got = [[17.; 6]; 7];
                assert!(kernel(&w, &safe[..10], &mut got));
                assert_eq!(
                    got.map(|r| r.map(f32::to_bits)),
                    expected.map(|r| r.map(f32::to_bits))
                );
            }
        }
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512vnni",
            target_feature = "avx512vl",
            target_feature = "f16c",
            target_feature = "fma"
        ))]
        for kernel in [
            pair_prefix_sign,
            pair_prefix_prefetch,
            pair_prefix_wide,
            pair_prefix_rows::<2>,
            pair_prefix_rows::<4>,
            pair_prefix_sign_rows::<2>,
            pair_prefix_sign_rows::<4>,
        ] {
            let mut got = [[17.; 6]; 7];
            assert!(!kernel(&w, &x[..9], &mut got));
            assert!(!kernel(&w[..34], &x[..10], &mut got));
            assert!(kernel(&w, &x[..10], &mut got));
            assert_eq!(
                got.map(|r| r.map(f32::to_bits)),
                padded.map(|r| r.map(f32::to_bits))
            );
        }
        for (a, b) in padded.iter().zip(y) {
            assert_eq!(a[..2], b[..2]);
            assert_eq!(a[2..], [17.; 4]);
        }
        assert!(matvec_prefix::<3, 6>(&w, &x[..15], &mut padded));
        for (a, b) in padded.iter().zip(y) {
            assert_eq!(a[..3], b[..3]);
            assert_eq!(a[3..], [17.; 3]);
        }
        assert!(matvec_prefix::<4, 6>(&w, &x[..20], &mut padded));
        for (a, b) in padded.iter().zip(y) {
            assert_eq!(a[..4], b[..4]);
            assert_eq!(a[4..], [17.; 2]);
        }
        assert!(matvec_prefix::<5, 6>(&w, &x[..25], &mut padded));
        for (a, b) in padded.iter().zip(y) {
            assert_eq!(a[..5], b[..5]);
            assert_eq!(a[5], 17.);
        }
        assert!(!matvec_prefix::<7, 6>(&w, &w, &mut padded));
        assert!(!matvec_prefix::<3, 6>(&w, &x[..14], &mut padded));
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
        {
            let mut it = packed::expand(&x);
            let expanded: [_; 5] = core::array::from_fn(|_| it.next().unwrap());
            let mut e = [[0.; 6]; 7];
            assert!(packed::apply_expanded(&w, &expanded, &mut e));
            assert_eq!(e, y);
            assert!(!packed::apply_expanded(&w[..34], &expanded, &mut e));
            let mut it = packed::pack(&x);
            let packed: [_; 5] = core::array::from_fn(|_| it.next().unwrap());
            let mut z = [[0.; 6]; 7];
            assert!(packed::apply(&w, &packed, &mut z));
            assert_eq!(z, y);
            #[cfg(target_arch = "x86_64")]
            {
                z.fill([f32::NAN; 6]);
                assert!(packed::apply512(&w, &packed, &mut z));
                assert_eq!(z, y);
                for f in [
                    packed::apply_rows::<2>,
                    packed::apply_rows::<3>,
                    packed::apply512_rows::<2>,
                    packed::apply512_rows::<3>,
                    packed::apply512_rows::<4>,
                    packed::apply512_pairs,
                ] {
                    z.fill([f32::NAN; 6]);
                    assert!(f(&w, &packed, &mut z));
                    assert_eq!(z, y);
                }
                let mut it = packed::corrected(&x);
                let corrected: [_; 5] = core::array::from_fn(|_| it.next().unwrap());
                for f in [
                    packed::apply_corrected::<2>,
                    packed::apply_corrected::<3>,
                    packed::apply_corrected::<4>,
                    packed::apply_stream::<4>,
                    packed::apply_stream::<6>,
                ] {
                    z.fill([f32::NAN; 6]);
                    assert!(f(&w, &corrected, &mut z));
                    assert_eq!(
                        z.map(|r| r.map(f32::to_bits)),
                        y.map(|r| r.map(f32::to_bits))
                    );
                    assert!(!f(&w[..34], &corrected, &mut z));
                }
                assert!(!packed::apply512(&w[..34], &packed, &mut z));
            }
        }
        for (i, col) in x.chunks_exact(5).enumerate() {
            let mut z = [0.; 7];
            assert!(matvec(&w, col, &mut z));
            assert_eq!(z, y.map(|r| r[i]));
        }
        assert!(!matvec6(&w, &x[..29], &mut y));
        assert!(!matvec6(&w[..34], &x, &mut y));
        assert!(!matvec6(&[], &[], &mut y));
    }
    #[test]
    fn activation_factor_matches_every_finite_half() {
        for bits in 0..=u16::MAX {
            if bits & 0x7c00 == 0x7c00 {
                continue;
            }
            let block = Block {
                scale: bits.to_le_bytes(),
                values: [0; 32],
            };
            assert_eq!(
                block.factor().to_bits(),
                scale(&block).to_bits(),
                "{bits:04x}"
            );
        }
    }

    #[test]
    fn half_scale() {
        for (h, v) in [
            (1u16, 1.0 / 16777216.0),
            (0xbc00, -1.),
            (0x7bff, 65504.),
            (0x7c00, f32::INFINITY),
        ] {
            assert_eq!(
                scale(&Block {
                    scale: h.to_le_bytes(),
                    values: [0; 32]
                }),
                v
            );
        }
    }
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512vnni",
    target_feature = "avx512vl",
    target_feature = "f16c",
    target_feature = "fma"
))]
#[repr(C, align(64))]
struct SignedInput {
    values: [i8; 32],
    correction: [i32; 8],
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512vnni",
    target_feature = "avx512vl",
    target_feature = "f16c",
    target_feature = "fma"
))]
pub struct AlignedSix<const B: usize> {
    data: [[SignedInput; 6]; B],
    scales: [[f32; 6]; B],
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512vnni",
    target_feature = "avx512vl",
    target_feature = "f16c",
    target_feature = "fma"
))]
impl<const B: usize> AlignedSix<B> {
    pub fn pack(x: &[Block]) -> Self {
        assert_eq!(x.len(), 6 * B);
        Self {
            data: core::array::from_fn(|k| {
                core::array::from_fn(|c| {
                    let values = x[c * B + k].values;
                    SignedInput {
                        values,
                        correction: lane_correction(&values),
                    }
                })
            }),
            scales: core::array::from_fn(|k| core::array::from_fn(|c| scale(&x[c * B + k]))),
        }
    }
}

// Sixteen rows of B quantized blocks each. Each cache line holds a pair of rows
// with unsigned bytes ready for VPDPBUSD. Keep the original FP16 factors.
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512vnni",
    target_feature = "avx512vl",
    target_feature = "f16c",
    target_feature = "fma"
))]
#[repr(C, align(64))]
pub struct Panel16<const B: usize> {
    pairs: [[[u8; 64]; 8]; B],
    scales: [[[u8; 2]; 16]; B],
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512vnni",
    target_feature = "avx512vl",
    target_feature = "f16c",
    target_feature = "fma"
))]
// One dword of each of 16 rows per vector. Each accumulator keeps one
// of the original eight dot-product lanes, with no scale permutation.
#[repr(C, align(64))]
pub struct Lanes<const B: usize> {
    values: [[[u8; 64]; 8]; B],
    scales: [[[u8; 2]; 16]; B],
}
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512vnni",
    target_feature = "avx512vl",
    target_feature = "f16c",
    target_feature = "fma"
))]
impl<const B: usize> Lanes<B> {
    pub fn transpose(p: &Panel16<B>) -> Self {
        let mut out = Self {
            values: [[[0; 64]; 8]; B],
            scales: p.scales,
        };
        for (row, dst) in p.pairs.iter().zip(&mut out.values) {
            for (r, src) in row
                .iter()
                .flat_map(|pair| pair.chunks_exact(32))
                .enumerate()
            {
                for (v, d) in dst.iter_mut().zip(src.chunks_exact(4)) {
                    v[r * 4..r * 4 + 4].copy_from_slice(d);
                }
            }
        }
        out
    }

    pub fn score(&self, x: &[Single; B], out: &mut [f32; 16]) {
        *out = self.columns([x])[0];
    }

    pub fn score2(&self, x: &[[Single; B]; 2], out: &mut [[f32; 2]; 16]) {
        let [a, b] = self.columns([&x[0], &x[1]]);
        *out = core::array::from_fn(|i| [a[i], b[i]]);
    }

    #[inline(always)]
    fn columns<const C: usize>(&self, x: [&[Single; B]; C]) -> [[f32; 16]; C] {
        use core::arch::x86_64::*;
        // Each load spans exactly one scale row, input dword or weight vector.
        // Keep eight partial sums per position and reuse the weight in both.
        unsafe {
            let mut acc = [[_mm512_setzero_ps(); 8]; C];
            for k in 0..B {
                let s = _mm512_cvtph_ps(_mm256_loadu_si256(self.scales[k].as_ptr().cast()));
                let scales = x.map(|col| _mm512_mul_ps(s, _mm512_set1_ps(col[k].scale)));
                for i in 0..8 {
                    let w = _mm512_loadu_si512(self.values[k][i].as_ptr().cast());
                    for c in 0..C {
                        let input = &x[c][k];
                        let bytes = _mm512_set1_epi32(
                            input.values.as_ptr().cast::<i32>().add(i).read_unaligned(),
                        );
                        let bias = _mm512_set1_epi32(input.correction[i]);
                        let dot = _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(bias, w, bytes));
                        acc[c][i] = _mm512_fmadd_ps(dot, scales[c], acc[c][i]);
                    }
                }
            }
            acc.map(|a| {
                let four: [_; 4] = core::array::from_fn(|i| _mm512_add_ps(a[i], a[i + 4]));
                let even = _mm512_add_ps(four[0], four[2]);
                let odd = _mm512_add_ps(four[1], four[3]);
                let mut result = [0.; 16];
                _mm512_storeu_ps(result.as_mut_ptr(), _mm512_add_ps(even, odd));
                result
            })
        }
    }
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512vnni",
    target_feature = "avx512vl",
    target_feature = "f16c",
    target_feature = "fma"
))]
pub type Head16 = Panel16<64>;
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512vnni",
    target_feature = "avx512vl",
    target_feature = "f16c",
    target_feature = "fma"
))]
impl<const B: usize> Panel16<B> {
    pub fn pack(rows: &[Block]) -> Self {
        assert_eq!(rows.len(), 16 * B);
        let mut result = Self {
            pairs: [[[0; 64]; 8]; B],
            scales: [[[0; 2]; 16]; B],
        };
        for (i, row) in rows.chunks_exact(B).enumerate() {
            for (k, b) in row.iter().enumerate() {
                result.scales[k][i] = b.scale;
                result.pairs[k][i / 2][i % 2 * 32..i % 2 * 32 + 32]
                    .copy_from_slice(&b.values.map(|v| v as u8 ^ 128));
            }
        }
        result
    }
    pub fn score(&self, x: &[Single; B], out: &mut [f32; 16]) {
        self.score_impl::<true>(x, out)
    }
    #[inline(always)]
    fn score_impl<const WIDE: bool>(&self, x: &[Single; B], out: &mut [f32; 16]) {
        use core::arch::x86_64::*;
        // All vector loads stay within a full pair, a factor row or an
        // activation. Preserve the eight independent FMAs of each output.
        unsafe {
            let mut acc = [_mm512_setzero_ps(); 8];
            for (k, input) in x.iter().enumerate() {
                let bytes =
                    _mm512_broadcast_i64x4(_mm256_loadu_si256(input.values.as_ptr().cast()));
                let correction =
                    _mm512_broadcast_i64x4(_mm256_loadu_si256(input.correction.as_ptr().cast()));
                let s = _mm512_cvtph_ps(_mm256_loadu_si256(self.scales[k].as_ptr().cast()));
                let scales = _mm512_mul_ps(s, _mm512_set1_ps(input.scale));
                for (r, v) in acc.iter_mut().enumerate() {
                    let indices = _mm512_mask_mov_epi32(
                        _mm512_set1_epi32((2 * r) as i32),
                        0xff00,
                        _mm512_set1_epi32((2 * r + 1) as i32),
                    );
                    let weights = _mm512_loadu_si512(self.pairs[k][r].as_ptr().cast());
                    let dots = _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(correction, weights, bytes));
                    *v = _mm512_fmadd_ps(dots, _mm512_permutexvar_ps(indices, scales), *v);
                }
            }
            if WIDE {
                // Each ZMM holds two rows of eight partial sums. Merge pairs
                // of registers at each level of the existing 4/2/1 tree.
                let four: [_; 4] = core::array::from_fn(|i| {
                    let (a, b) = (acc[2 * i], acc[2 * i + 1]);
                    _mm512_add_ps(
                        _mm512_shuffle_f32x4::<0xdd>(a, b),
                        _mm512_shuffle_f32x4::<0x88>(a, b),
                    )
                });
                let two: [_; 2] = core::array::from_fn(|i| {
                    let (a, b) = (four[2 * i], four[2 * i + 1]);
                    _mm512_add_ps(
                        _mm512_shuffle_ps::<0x44>(a, b),
                        _mm512_shuffle_ps::<0xee>(a, b),
                    )
                });
                let [a, b] = two;
                let sums = _mm512_add_ps(
                    _mm512_shuffle_ps::<0x88>(a, b),
                    _mm512_shuffle_ps::<0xdd>(a, b),
                );
                // Each 128-bit lane now holds rows i, i+4, i+8, i+12.
                let order = _mm512_setr_epi32(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
                _mm512_storeu_ps(out.as_mut_ptr(), _mm512_permutexvar_ps(order, sums));
                return;
            }
            for (dst, v) in out.chunks_exact_mut(2).zip(acc) {
                let halves = [
                    _mm512_castps512_ps256(v),
                    _mm512_castps512_ps256(_mm512_shuffle_f32x4::<0xee>(v, v)),
                ];
                for (y, h) in dst.iter_mut().zip(halves) {
                    let a = _mm_add_ps(_mm256_extractf128_ps::<1>(h), _mm256_castps256_ps128(h));
                    let b = _mm_add_ps(a, _mm_movehl_ps(a, a));
                    *y = _mm_cvtss_f32(_mm_add_ss(b, _mm_movehdup_ps(b)));
                }
            }
        }
    }

    /// Reuse pairs of weight rows across six independent activation columns.
    pub fn score6<const PAIRS: usize>(&self, x: &[[Single; 6]; B], out: &mut [[f32; 6]; 16]) {
        self.score6_chunked::<PAIRS, B>(x, out)
    }

    /// Keep a slice of the weights and six activations in L1 between row tiles.
    pub fn score6_chunked<const PAIRS: usize, const K: usize>(
        &self,
        x: &[[Single; 6]; B],
        out: &mut [[f32; 6]; 16],
    ) {
        self.score6_tile::<PAIRS, K, 6>(x, out)
    }

    /// Four pairs by three columns keeps twelve independent accumulators
    /// while sharing each activation broadcast across twice as many rows.
    pub fn score6_tile<const PAIRS: usize, const K: usize, const C: usize>(
        &self,
        x: &[[Single; 6]; B],
        out: &mut [[f32; 6]; 16],
    ) {
        self.score6_impl::<PAIRS, K, C, true>(x, out)
    }

    // Each pair holds two rows of eight partial sums. After the first
    // shuffle each 128-bit lane belongs to a different output row.
    #[inline(always)]
    fn reduce_columns<const P: usize, const TWO: bool>(
        cols: &[[core::arch::x86_64::__m512; P]],
        r: usize,
    ) -> core::arch::x86_64::__m512 {
        use core::arch::x86_64::*;
        // AVX-512 is enabled for Panel16. No memory is accessed by these shuffles.
        unsafe {
            let four = |v: &[__m512; P], r: usize| {
                let (a, b) = (v[r], v[r + 1]);
                _mm512_add_ps(
                    _mm512_shuffle_f32x4::<0xdd>(a, b),
                    _mm512_shuffle_f32x4::<0x88>(a, b),
                )
            };
            let two = |a, b| {
                _mm512_add_ps(
                    _mm512_shuffle_ps::<0x44>(a, b),
                    _mm512_shuffle_ps::<0xee>(a, b),
                )
            };
            let a = two(four(&cols[0], r), four(&cols[1], r));
            // Use the last two slots for the next four rows in a
            // two-column tile. Otherwise finish the first four columns,
            // duplicating column 2 if there are only three.
            let b = if TWO {
                two(four(&cols[0], r + 2), four(&cols[1], r + 2))
            } else {
                let c = four(&cols[2], r);
                let d = if cols.len() == 4 {
                    four(&cols[3], r)
                } else {
                    c
                };
                two(c, d)
            };
            _mm512_add_ps(
                _mm512_shuffle_ps::<0x88>(a, b),
                _mm512_shuffle_ps::<0xdd>(a, b),
            )
        }
    }

    #[inline(always)]
    pub fn score6_aligned<const P: usize>(&self, x: &AlignedSix<B>, out: &mut [[f32; 6]; 16]) {
        self.score_kernel::<6, P, B, 6, true>(
            |k, c| {
                let a = &x.data[k][c];
                (&a.values, &a.correction, x.scales[k][c])
            },
            out,
        )
    }

    fn score6_impl<const PAIRS: usize, const K: usize, const C: usize, const WIDE: bool>(
        &self,
        x: &[[Single; 6]; B],
        out: &mut [[f32; 6]; 16],
    ) {
        self.score_kernel::<6, PAIRS, K, C, WIDE>(
            |k, c| {
                let a = &x[k][c];
                (&a.values, &a.correction, a.scale)
            },
            out,
        )
    }

    /// Score two to five live positions from a resident 16-row panel.
    pub fn score_prefix<const N: usize>(&self, x: &[[Single; N]; B], out: &mut [[f32; N]; 16]) {
        // Shared expert gate/up and down use 64 and 16 blocks respectively.
        if N == 2 && matches!(B, 16 | 64) {
            let pair = x.as_flattened().as_chunks::<2>().0.try_into().unwrap();
            let rows = out.as_flattened_mut().as_chunks_mut::<2>().0.try_into().unwrap();
            if B == 64 {
                self.score2_full(pair, rows)
            } else {
                // Streaming 40 down matrices regressed with the 16-row kernel.
                self.score2(pair, rows)
            }
        } else if B == 128 && matches!(N, 3 | 4) {
            self.score_short::<N, true>(x, out)
        } else {
            self.score_short::<N, false>(x, out)
        }
    }

    #[inline(always)]
    fn score_short<const N: usize, const WIDE: bool>(
        &self,
        x: &[[Single; N]; B],
        out: &mut [[f32; N]; 16],
    ) {
        self.score_kernel::<N, 4, B, N, WIDE>(
            |k, c| {
                let a = &x[k][c];
                (&a.values, &a.correction, a.scale)
            },
            out,
        )
    }

    /// Short residual projections share the same panels as full tiles.
    /// Narrow the generic mixer width before instantiating the VNNI kernel.
    pub fn score_mix<const N: usize>(&self, x: &[[Single; N]; B], out: &mut [[f32; N]; 16]) {
        macro_rules! run {
            ($n:literal, $method:ident) => {
                self.$method(
                    x.as_flattened().as_chunks::<$n>().0.try_into().unwrap(),
                    out.as_flattened_mut()
                        .as_chunks_mut::<$n>()
                        .0
                        .try_into()
                        .unwrap(),
                )
            };
        }
        match N {
            2 => run!(2, score2_lane),
            3 => run!(3, score_prefix),
            4 => run!(4, score_prefix),
            5 => run!(5, score_prefix),
            _ => unreachable!("short mix width"),
        }
    }

    /// DFlash uses five masked positions. The anchor has no prediction.
    pub fn score5(&self, x: &[[Single; 5]; B], out: &mut [[f32; 5]; 16]) {
        self.score_kernel::<5, 2, 16, 5, false>(
            |k, c| {
                let a = &x[k][c];
                (&a.values, &a.correction, a.scale)
            },
            out,
        )
    }

    /// Score only the live positions of a two-token verification.
    pub fn score2(&self, x: &[[Single; 2]; B], out: &mut [[f32; 2]; 16]) {
        self.score2_impl::<true>(x, out)
    }
    /// Read each scale vector and activation pair once for all sixteen rows.
    pub fn score2_full(&self, x: &[[Single; 2]; B], out: &mut [[f32; 2]; 16]) {
        self.score2_paired::<false>(x, out)
    }

    /// Arrange even and odd scales in separate halves before broadcasting
    /// within 128-bit lanes. The FMA sequence for every dot stays unchanged.
    pub fn score2_lane(&self, x: &[[Single; 2]; B], out: &mut [[f32; 2]; 16]) {
        self.score2_paired::<true>(x, out)
    }

    #[inline(always)]
    fn score2_paired<const LANES: bool>(&self, x: &[[Single; 2]; B], out: &mut [[f32; 2]; 16]) {
        use core::arch::x86_64::*;
        // One full 64-byte weight pair and two 32-byte inputs per dot product.
        // Each half of the result writes eight complete two-column rows.
        unsafe {
            let mut acc = [[_mm512_setzero_ps(); 8]; 2];
            for (k, pair) in x.iter().enumerate() {
                let s = _mm512_cvtph_ps(_mm256_loadu_si256(self.scales[k].as_ptr().cast()));
                let inputs = pair.each_ref().map(|a| {
                    (
                        _mm512_broadcast_i64x4(_mm256_loadu_si256(a.values.as_ptr().cast())),
                        _mm512_broadcast_i64x4(_mm256_loadu_si256(a.correction.as_ptr().cast())),
                        _mm512_set1_ps(a.scale),
                    )
                });
                let lanes = if LANES {
                    [0, 8].map(|base| {
                        let order =
                            _mm512_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6, 1, 3, 5, 7, 1, 3, 5, 7);
                        let indices = _mm512_add_epi32(order, _mm512_set1_epi32(base));
                        // LLVM folds the two-stage shuffle back into eight
                        // distinct index vectors unless the first is explicit.
                        let arranged: __m512;
                        core::arch::asm!(
                            "vpermps {out}, {idx}, {src}",
                            out = lateout(zmm_reg) arranged,
                            idx = in(zmm_reg) indices,
                            src = in(zmm_reg) s,
                            options(pure, nomem, nostack, preserves_flags),
                        );
                        arranged
                    })
                } else {
                    [s; 2]
                };
                for r in 0..8 {
                    let scale = if LANES {
                        let v = lanes[r / 4];
                        match r % 4 {
                            0 => _mm512_permute_ps::<0x00>(v),
                            1 => _mm512_permute_ps::<0x55>(v),
                            2 => _mm512_permute_ps::<0xaa>(v),
                            _ => _mm512_permute_ps::<0xff>(v),
                        }
                    } else {
                        let indices = _mm512_mask_mov_epi32(
                            _mm512_set1_epi32((2 * r) as i32),
                            0xff00,
                            _mm512_set1_epi32((2 * r + 1) as i32),
                        );
                        _mm512_permutexvar_ps(indices, s)
                    };
                    let w = _mm512_loadu_si512(self.pairs[k][r].as_ptr().cast());
                    for (c, &(v, correction, factor)) in inputs.iter().enumerate() {
                        let d = _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(correction, w, v));
                        acc[c][r] = _mm512_fmadd_ps(d, _mm512_mul_ps(factor, scale), acc[c][r]);
                    }
                }
            }
            let order = _mm512_setr_epi32(0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15);
            for (i, dst) in out.chunks_exact_mut(8).enumerate() {
                let sums = Self::reduce_columns::<8, true>(&acc, 4 * i);
                _mm512_storeu_ps(
                    dst.as_flattened_mut().as_mut_ptr(),
                    _mm512_permutexvar_ps(order, sums),
                );
            }
        }
    }
    fn score2_impl<const WIDE: bool>(&self, x: &[[Single; 2]; B], out: &mut [[f32; 2]; 16]) {
        self.score_kernel::<2, 4, B, 2, WIDE>(
            |k, c| {
                let a = &x[k][c];
                (&a.values, &a.correction, a.scale)
            },
            out,
        )
    }

    #[inline(always)]
    fn score_kernel<
        'a,
        const N: usize,
        const PAIRS: usize,
        const K: usize,
        const C: usize,
        const WIDE: bool,
    >(
        &self,
        input: impl Fn(usize, usize) -> (&'a [i8; 32], &'a [i32; 8], f32),
        out: &mut [[f32; N]; 16],
    ) {
        const {
            assert!(K > 0 && B % K == 0);
        }
        use core::arch::x86_64::*;
        const {
            assert!(
                matches!((N, PAIRS, C), (6, 2, 6) | (6, 4, 6) | (6, 4, 3))
                    || (N >= 3 && N <= 5 && PAIRS == 4 && C == N)
                    || (N == 5 && PAIRS == 2 && C == 5 && !WIDE)
                    || (N == 2 && PAIRS == 4 && C == 2)
            );
        }
        // The tile divides all eight pairs. Each load reads exactly one
        // 64-byte pair, 16 half scales or 32 bytes from a Single.
        unsafe {
            let mut partial = [[[_mm512_setzero_ps(); PAIRS]; C]; 4];
            let mut left = [_mm512_setzero_ps(); 2];
            for start in (0..B).step_by(K) {
                for tile in 0..8 * N / (PAIRS * C) {
                    let base = tile / (N / C) * PAIRS;
                    let col0 = tile % (N / C) * C;
                    // Full-width panels have no intermediate K boundary.
                    // Avoid zeroing and reloading partial vectors on the stack.
                    let mut acc = if K == B {
                        [[_mm512_setzero_ps(); PAIRS]; C]
                    } else {
                        partial[tile]
                    };
                    for k in start..start + K {
                        let s = _mm512_cvtph_ps(_mm256_loadu_si256(self.scales[k].as_ptr().cast()));
                        let mut scales = [_mm512_setzero_ps(); PAIRS];
                        let mut weights = [_mm512_setzero_si512(); PAIRS];
                        for r in 0..PAIRS {
                            let i = base + r;
                            let indices = _mm512_mask_mov_epi32(
                                _mm512_set1_epi32((2 * i) as i32),
                                0xff00,
                                _mm512_set1_epi32((2 * i + 1) as i32),
                            );
                            scales[r] = _mm512_permutexvar_ps(indices, s);
                            weights[r] = _mm512_loadu_si512(self.pairs[k][i].as_ptr().cast());
                        }
                        for (c, v) in acc.iter_mut().enumerate() {
                            let (values, bias, scale) = input(k, col0 + c);
                            let bytes =
                                _mm512_broadcast_i64x4(_mm256_loadu_si256(values.as_ptr().cast()));
                            let correction =
                                _mm512_broadcast_i64x4(_mm256_loadu_si256(bias.as_ptr().cast()));
                            let factor = _mm512_set1_ps(scale);
                            for r in 0..PAIRS {
                                let d = _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(
                                    correction, weights[r], bytes,
                                ));
                                v[r] = _mm512_fmadd_ps(d, _mm512_mul_ps(factor, scales[r]), v[r]);
                            }
                        }
                    }
                    if start + K < B {
                        partial[tile] = acc;
                        continue;
                    }
                    if WIDE && matches!(N, 3 | 4) {
                        // Each lane contains the columns of one row. Drop the
                        // duplicate last column without touching the next row.
                        for r in 0..2 {
                            let sums = Self::reduce_columns::<PAIRS, false>(&acc, 2 * r);
                            let dst = out[2 * base + 4 * r..][..4].as_flattened_mut();
                            if N == 3 {
                                let order = _mm512_setr_epi32(
                                    0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 0, 0, 0, 0,
                                );
                                _mm512_mask_storeu_ps(
                                    dst.as_mut_ptr(),
                                    0xfff,
                                    _mm512_permutexvar_ps(order, sums),
                                );
                            } else {
                                _mm512_storeu_ps(dst.as_mut_ptr(), sums);
                            }
                        }
                        continue;
                    }
                    if N == 2 && WIDE {
                        let sums = Self::reduce_columns::<PAIRS, true>(&acc, 0);
                        let order =
                            _mm512_setr_epi32(0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15);
                        let dst = out[2 * base..][..8].as_flattened_mut();
                        _mm512_storeu_ps(dst.as_mut_ptr(), _mm512_permutexvar_ps(order, sums));
                        continue;
                    }
                    if WIDE && N == 6 {
                        // 8x3 tiles arrive in consecutive left/right pairs.
                        // For 4x6 and 8x6 both halves already reside in acc.
                        for r in 0..PAIRS / 2 {
                            if col0 == 0 {
                                left[r] = Self::reduce_columns::<PAIRS, false>(&acc, 2 * r);
                            }
                            if col0 + C == 6 {
                                let a = left[r];
                                let b = Self::reduce_columns::<PAIRS, false>(&acc[C - 3..], 2 * r);
                                let lo = _mm512_setr_epi32(
                                    0, 1, 2, 16, 17, 18, 4, 5, 6, 20, 21, 22, 8, 9, 10, 24,
                                );
                                let hi = _mm512_setr_epi32(
                                    25, 26, 12, 13, 14, 28, 29, 30, 0, 0, 0, 0, 0, 0, 0, 0,
                                );
                                // Four complete rows, written as 16 + 8 floats.
                                let dst = out[2 * base + 4 * r..][..4].as_flattened_mut();
                                _mm512_storeu_ps(
                                    dst.as_mut_ptr(),
                                    _mm512_permutex2var_ps(a, lo, b),
                                );
                                _mm256_storeu_ps(
                                    dst.as_mut_ptr().add(16),
                                    _mm512_castps512_ps256(_mm512_permutex2var_ps(a, hi, b)),
                                );
                            }
                        }
                        continue;
                    }
                    for (col, values) in acc.into_iter().enumerate() {
                        for (r, v) in values.into_iter().enumerate() {
                            let halves = [
                                _mm512_castps512_ps256(v),
                                _mm512_castps512_ps256(_mm512_shuffle_f32x4::<0xee>(v, v)),
                            ];
                            for (j, h) in halves.into_iter().enumerate() {
                                let a = _mm_add_ps(
                                    _mm256_extractf128_ps::<1>(h),
                                    _mm256_castps256_ps128(h),
                                );
                                let b = _mm_add_ps(a, _mm_movehl_ps(a, a));
                                out[2 * (base + r) + j][col0 + col] =
                                    _mm_cvtss_f32(_mm_add_ss(b, _mm_movehdup_ps(b)));
                            }
                        }
                    }
                }
            }
        }
    }
}
/// Eight rows, two per ZMM. Keep the original GGUF stride and eight
/// independent FP32 accumulators per row, including the reduction order.
pub fn single_pairs(matrix: &[Block], input: &[Single], out: &mut [f32]) -> bool {
    single_pairs_impl::<false>(matrix, input, out)
}

/// Convert all eight GGUF scales at once before broadcasting by row pair.
pub fn single_pairs_scales(matrix: &[Block], input: &[Single], out: &mut [f32]) -> bool {
    single_pairs_impl::<true>(matrix, input, out)
}

fn single_pairs_impl<const GROUP: bool>(
    matrix: &[Block],
    input: &[Single],
    out: &mut [f32],
) -> bool {
    let n = input.len();
    if n == 0 || n.checked_mul(out.len()) != Some(matrix.len()) {
        return false;
    }
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512vl",
        target_feature = "f16c",
        target_feature = "fma"
    ))]
    {
        use core::arch::x86_64::*;
        let groups = matrix.chunks_exact(8 * n);
        let tail = groups.remainder();
        let mut rows = out.chunks_exact_mut(8);
        // Each group contains eight complete rows by the shape check above.
        unsafe {
            for (w, dst) in groups.zip(rows.by_ref()) {
                let mut acc = [_mm512_setzero_ps(); 4];
                for (k, x) in input.iter().enumerate() {
                    let bytes =
                        _mm512_broadcast_i64x4(_mm256_loadu_si256(x.values.as_ptr().cast()));
                    let corr =
                        _mm512_broadcast_i64x4(_mm256_loadu_si256(x.correction.as_ptr().cast()));
                    let factors = if GROUP {
                        let h: [u16; 8] = core::array::from_fn(|r| {
                            u16::from_le_bytes(w.get_unchecked(r * n + k).scale)
                        });
                        let f = _mm256_cvtph_ps(_mm_loadu_si128(h.as_ptr().cast()));
                        _mm512_castps256_ps512(_mm256_mul_ps(f, _mm256_set1_ps(x.scale)))
                    } else {
                        _mm512_setzero_ps()
                    };
                    for (i, v) in acc.iter_mut().enumerate() {
                        let a = w.get_unchecked(2 * i * n + k);
                        let b = w.get_unchecked((2 * i + 1) * n + k);
                        let pair = _mm512_inserti64x4::<1>(
                            _mm512_castsi256_si512(_mm256_loadu_si256(a.values.as_ptr().cast())),
                            _mm256_loadu_si256(b.values.as_ptr().cast()),
                        );
                        let weights =
                            _mm512_xor_si512(pair, _mm512_set1_epi32(i32::from_ne_bytes([128; 4])));
                        let dots = _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(corr, weights, bytes));
                        let scales = if GROUP {
                            // Only the low eight converted lanes are addressed.
                            let indices = _mm512_mask_mov_epi32(
                                _mm512_set1_epi32((2 * i) as i32),
                                0xff00,
                                _mm512_set1_epi32((2 * i + 1) as i32),
                            );
                            _mm512_permutexvar_ps(indices, factors)
                        } else {
                            let s = _mm512_mask_mov_ps(
                                _mm512_set1_ps(a.factor()),
                                0xff00,
                                _mm512_set1_ps(b.factor()),
                            );
                            _mm512_mul_ps(s, _mm512_set1_ps(x.scale))
                        };
                        *v = _mm512_fmadd_ps(dots, scales, *v);
                    }
                }
                for (pair, v) in dst.chunks_exact_mut(2).zip(acc) {
                    for (y, h) in pair.iter_mut().zip([
                        _mm512_castps512_ps256(v),
                        _mm512_castps512_ps256(_mm512_shuffle_f32x4::<0xee>(v, v)),
                    ]) {
                        let a =
                            _mm_add_ps(_mm256_extractf128_ps::<1>(h), _mm256_castps256_ps128(h));
                        let b = _mm_add_ps(a, _mm_movehl_ps(a, a));
                        *y = _mm_cvtss_f32(_mm_add_ss(b, _mm_movehdup_ps(b)));
                    }
                }
            }
        }
        single_rows::<4>(tail, input, rows.into_remainder())
    }
    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512vl",
        target_feature = "f16c",
        target_feature = "fma"
    )))]
    single_rows::<4>(matrix, input, out)
}

#[test]
fn pairs_match_raw_rows() {
    for n in [1, 8, 64, 128] {
        let w: [Block; 128 * 19] = core::array::from_fn(|i| Block {
            scale: (0x2000 + ((i * 191) % 4096) as u16).to_le_bytes(),
            values: core::array::from_fn(|j| (i * 17 + j * 73) as i8),
        });
        let x: [Single; 128] = core::array::from_fn(|i| Single::pack(&w[i]));
        let mut expected = [0.; 19];
        let mut got = [f32::NAN; 19];
        assert!(matvec(&w[..19 * n], &w[..n], &mut expected));
        assert!(!single_pairs(&w[..19 * n - 1], &x[..n], &mut got));
        assert!(got.iter().all(|v| v.is_nan()));
        assert!(single_pairs(&w[..19 * n], &x[..n], &mut got));
        assert_eq!(expected.map(f32::to_bits), got.map(f32::to_bits));
        got.fill(f32::NAN);
        assert!(single_pairs_scales(&w[..19 * n], &x[..n], &mut got));
        assert_eq!(expected.map(f32::to_bits), got.map(f32::to_bits));
    }
}

#[cfg(all(
    test,
    target_arch = "x86_64",
    target_feature = "avx512vnni",
    target_feature = "avx512vl",
    target_feature = "f16c",
    target_feature = "fma"
))]
mod panel_reduce {
    extern crate std;
    use super::*;
    use std::{hint::black_box, time::Instant, vec::Vec};

    fn block(i: usize) -> Block {
        Block {
            scale: (0x1800 + (i * 53 % 4096) as u16).to_le_bytes(),
            values: core::array::from_fn(|j| ((i * 71 + j * 29 + i * j) ^ (i >> 3)) as i8),
        }
    }
    #[test]
    #[ignore]
    fn profile_stream_finish() {
        for (n, rows) in [
            (8, 8192),
            (16, 2048),
            (64, 12288),
            (128, 2048),
            (64, 248320),
        ] {
            let w: Vec<_> = (0..n * rows).map(block).collect();
            let x: Vec<_> = (0..6 * n).map(|i| block(701 + i)).collect();
            let p: Vec<_> = packed::corrected(&x).collect();
            let mut gold = std::vec![[0.;6]; rows];
            let mut out = gold.clone();
            let mut times: [Vec<_>; 2] = Default::default();
            let mut ratios = Vec::new();
            for round in 0..15 {
                let mut ns = [0; 2];
                for mode in [round % 2, 1 - round % 2] {
                    let start = Instant::now();
                    let ok = if mode == 0 {
                        packed::stream_kernel::<6, false>(black_box(&w), &p, &mut gold)
                    } else {
                        packed::stream_kernel::<6, true>(black_box(&w), &p, &mut out)
                    };
                    ns[mode] = start.elapsed().as_nanos();
                    assert!(ok);
                }
                assert!(gold
                    .iter()
                    .zip(&out)
                    .all(|(a, b)| a.map(f32::to_bits) == b.map(f32::to_bits)));
                if round >= 2 {
                    for i in 0..2 {
                        times[i].push(ns[i]);
                    }
                    ratios.push(ns[0] as f64 / ns[1] as f64);
                }
            }
            ratios.sort_by(f64::total_cmp);
            std::println!(
                "stream_finish width={} rows={rows} ns={:?} speedup={:.4}",
                n * 32,
                times.map(|mut a| {
                    a.sort();
                    a[6]
                }),
                ratios[6]
            );
        }
    }

    fn lane_trial<const B: usize>(count: usize, rounds: usize) {
        assert_eq!(
            core::mem::size_of::<Lanes<B>>(),
            core::mem::size_of::<Panel16<B>>()
        );
        let weights: Vec<_> = (0..count)
            .map(|p| {
                Panel16::<B>::pack(
                    &(0..16 * B)
                        .map(|k| block(p * 16 * B + k))
                        .collect::<Vec<_>>(),
                )
            })
            .collect();
        let lanes: Vec<_> = weights.iter().map(Lanes::transpose).collect();
        let x = core::array::from_fn(|i| Single::pack(&block(i + 701)));
        let pair = [x, core::array::from_fn(|i| Single::pack(&block(i + 9701)))];
        for (panel, lane) in weights.iter().zip(&lanes) {
            let mut got = [[0.; 2]; 16];
            lane.score2(&pair, &mut got);
            for (c, col) in pair.iter().enumerate() {
                let mut want = [0.; 16];
                panel.score(col, &mut want);
                assert_eq!(got.map(|v| v[c].to_bits()), want.map(f32::to_bits));
            }
        }
        let mut times: [Vec<_>; 2] = Default::default();
        let mut reference = std::vec![[0.;16];count];
        let mut out = reference.clone();
        for t in 0..rounds {
            for mode in [0, 1, 1, 0] {
                let start = Instant::now();
                if mode == 0 {
                    for (w, y) in black_box(&weights).iter().zip(&mut reference) {
                        w.score(&pair[0], y);
                    }
                    black_box(&reference);
                } else {
                    for (w, y) in black_box(&lanes).iter().zip(&mut out) {
                        w.score(&pair[0], y);
                    }
                    black_box(&out);
                }
                if t > 0 {
                    times[mode].push(start.elapsed().as_nanos());
                }
                if mode == 1 {
                    for (a, b) in reference.iter().zip(&out) {
                        assert_eq!(a.map(f32::to_bits), b.map(f32::to_bits));
                    }
                }
            }
        }
        if rounds > 1 {
            let ns = times.map(|mut v| {
                v.sort_unstable();
                (v[v.len() / 2 - 1] + v[v.len() / 2]) / 2
            });
            std::println!(
                "q8_lanes width={} rows={} panel_lanes_ns={ns:?}",
                32 * B,
                16 * count
            );
        }
    }

    #[test]
    fn lane_bits() {
        lane_trial::<1>(9, 1);
        lane_trial::<64>(12, 1);
        lane_trial::<128>(7, 1);
    }
    #[test]
    #[ignore = "one CPU thread, single activation, prepacked weights"]
    fn profile_lane_layout() {
        lane_trial::<64>(8, 101);
        lane_trial::<64>(768, 21);
        lane_trial::<128>(128, 41);
        lane_trial::<64>(15520, 6);
    }

    fn compare<const B: usize>(count: usize, rounds: usize) {
        let weights: Vec<_> = (0..count)
            .map(|p| {
                Panel16::<B>::pack(
                    &(0..16 * B)
                        .map(|k| block(p * 16 * B + k))
                        .collect::<Vec<_>>(),
                )
            })
            .collect();
        let x = core::array::from_fn(|i| Single::pack(&block(i + 701)));
        let mut times: [Vec<_>; 2] = Default::default();
        let mut reference = std::vec![[0.;16];count];
        let mut out = reference.clone();
        for t in 0..rounds {
            for mode in [0, 1, 1, 0] {
                let start = Instant::now();
                let dst = if mode == 0 { &mut reference } else { &mut out };
                for (w, y) in black_box(&weights).iter().zip(dst.iter_mut()) {
                    if mode == 0 {
                        w.score_impl::<false>(&x, y)
                    } else {
                        w.score(&x, y)
                    }
                }
                black_box(&dst);
                let ns = start.elapsed().as_nanos();
                if t > 1 {
                    times[mode].push(ns);
                }
                if mode == 1 {
                    for (a, b) in reference.iter().zip(&out) {
                        assert_eq!(a.map(f32::to_bits), b.map(f32::to_bits));
                    }
                }
            }
        }
        if rounds > 2 {
            let ns = times.map(|mut v| {
                v.sort_unstable();
                (v[v.len() / 2 - 1] + v[v.len() / 2]) / 2
            });
            std::println!(
                "reduce16 width={} rows={} old_wide_ns={ns:?}",
                32 * B,
                16 * count
            );
        }
    }
    fn six<const B: usize, const P: usize, const K: usize, const C: usize>(
        count: usize,
        rounds: usize,
    ) {
        let panels: Vec<_> = (0..count)
            .map(|p| {
                Panel16::<B>::pack(
                    &(0..16 * B)
                        .map(|k| block(p * 16 * B + k))
                        .collect::<Vec<_>>(),
                )
            })
            .collect();
        let x = core::array::from_fn(|i| {
            core::array::from_fn(|c| Single::pack(&block(i + c * 71 + 193)))
        });
        let mut times: [Vec<_>; 2] = Default::default();
        let mut reference = std::vec![[[0.;6];16];count];
        let mut out = reference.clone();
        for t in 0..rounds {
            for mode in [0, 1, 1, 0] {
                let start = Instant::now();
                let dst = if mode == 0 { &mut reference } else { &mut out };
                for (w, y) in black_box(&panels).iter().zip(dst.iter_mut()) {
                    if mode == 0 {
                        w.score6_impl::<P, K, C, false>(&x, y)
                    } else {
                        w.score6_tile::<P, K, C>(&x, y)
                    }
                }
                black_box(&dst);
                let ns = start.elapsed().as_nanos();
                if t > 1 {
                    times[mode].push(ns);
                }
                if mode == 1 {
                    for (a, b) in reference.as_flattened().iter().zip(out.as_flattened()) {
                        assert_eq!(a.map(f32::to_bits), b.map(f32::to_bits));
                    }
                }
            }
        }
        if rounds > 2 {
            let ns = times.map(|mut v| {
                v.sort_unstable();
                (v[v.len() / 2 - 1] + v[v.len() / 2]) / 2
            });
            std::println!(
                "six width={} rows={} P={P} K={K} C={C} old_wide_ns={ns:?}",
                32 * B,
                16 * count
            );
        }
    }
    #[test]
    fn aligned_bits() {
        fn check<const B: usize, const P: usize>() {
            let rows: Vec<_> = (0..16 * B).map(block).collect();
            let panel = Panel16::<B>::pack(&rows);
            let raw: Vec<_> = (0..6 * B).map(|i| block(i + 391)).collect();
            let packed =
                core::array::from_fn(|k| core::array::from_fn(|c| Single::pack(&raw[c * B + k])));
            let mut a = [[0.; 6]; 16];
            let mut b = [[0.; 6]; 16];
            panel.score6::<P>(&packed, &mut a);
            panel.score6_aligned::<P>(&AlignedSix::pack(&raw), &mut b);
            for (v, w) in a.as_flattened().iter().zip(b.as_flattened()) {
                assert!(v.is_finite());
                assert_eq!(v.to_bits(), w.to_bits());
            }
        }
        check::<64, 2>();
        check::<128, 2>();
        check::<64, 4>();
        check::<128, 4>();
    }

    #[test]
    #[ignore = "single-thread two-column Q8_0 reduction timing"]
    fn profile_two() {
        let panels: Vec<_> = (0..768)
            .map(|p| {
                Panel16::<64>::pack(&(0..1024).map(|k| block(1024 * p + k)).collect::<Vec<_>>())
            })
            .collect();
        let input = core::array::from_fn(|i| {
            core::array::from_fn(|c| Single::pack(&block(i + 69 * c + 71)))
        });
        let mut times: [Vec<_>; 2] = Default::default();
        let mut a = std::vec![[[0.;2];16];panels.len()];
        let mut b = a.clone();
        for rep in 0..24 {
            for m in [rep % 2, 1 - rep % 2] {
                let dst = if m == 0 { &mut a } else { &mut b };
                let start = Instant::now();
                for (p, y) in black_box(&panels).iter().zip(dst.iter_mut()) {
                    if m == 0 {
                        p.score2_impl::<false>(&input, y)
                    } else {
                        p.score2(&input, y)
                    }
                }
                black_box(dst);
                if rep >= 4 {
                    times[m].push(start.elapsed().as_nanos());
                }
            }
            for (x, y) in a.as_flattened().iter().zip(b.as_flattened()) {
                assert_eq!(x.map(f32::to_bits), y.map(f32::to_bits));
            }
        }
        let ns = times.map(|mut v| {
            v.sort_unstable();
            (v[9] + v[10]) / 2
        });
        std::println!("panel_two old_wide_ns={ns:?}");
    }

    // The shared expert projects 1024 gate/up rows and 2048 down rows.
    // Compare one resident layer and a stream through all 40 layers.
    fn shared_pairs<const B: usize>(rows: usize, layers: usize) {
        let n = rows / 16 * layers;
        let panels: Vec<_> = (0..n)
            .map(|p| {
                Panel16::<B>::pack(
                    &(0..16 * B)
                        .map(|i| block(16 * B * p + i))
                        .collect::<Vec<_>>(),
                )
            })
            .collect();
        let x = core::array::from_fn(|i| {
            core::array::from_fn(|j| Single::pack(&block(31 + i + B * j)))
        });
        let mut times: [Vec<_>; 4] = Default::default();
        let mut actual = std::vec![[[0.; 2]; 16]; n];
        let mut reference = actual.clone();
        for (p, y) in panels.iter().zip(&mut reference) {
            p.score2_impl::<false>(&x, y);
        }
        for t in 0..32 {
            for i in 0..4 {
                let m = (t + if t & 4 == 0 { i } else { 3 - i }) % 4;
                actual.fill([[f32::NAN; 2]; 16]);
                let start = Instant::now();
                macro_rules! run {
                    ($method:ident) => {
                        for (p, y) in black_box(&panels).iter().zip(&mut actual) {
                            p.$method(&x, y);
                        }
                    };
                }
                match m {
                    0 => {
                        for (p, y) in black_box(&panels).iter().zip(&mut actual) {
                            p.score2_impl::<false>(&x, y);
                        }
                    }
                    1 if B == 16 => run!(score_prefix),
                    1 => run!(score2),
                    2 if B == 64 => run!(score_prefix),
                    2 => run!(score2_full),
                    _ => run!(score2_lane),
                }
                black_box(&actual);
                let ns = start.elapsed().as_nanos();
                if t >= 8 {
                    times[m].push(ns);
                }
                for (a, b) in actual.as_flattened().iter().zip(reference.as_flattened()) {
                    assert_eq!(a.map(f32::to_bits), b.map(f32::to_bits));
                }
            }
        }
        let ns = times.map(|mut v| {
            v.sort_unstable();
            (v[11] + v[12]) / 2
        });
        std::println!("shared_pairs blocks={B} layers={layers} prefix_pair_full_lane_ns={ns:?}");
    }

    #[test]
    #[ignore = "shared expert two-position projection timing"]
    fn profile_shared_pairs() {
        for _ in 0..3 {
            for layers in [1, 40] {
                shared_pairs::<64>(1024, layers);
                shared_pairs::<16>(2048, layers);
            }
        }
    }

    fn short<const B: usize, const N: usize>(count: usize) {
        let panels: Vec<_> = (0..count)
            .map(|p| {
                Panel16::<B>::pack(
                    &(0..(16 * B))
                        .map(|k| block((16 * B) * p + k))
                        .collect::<Vec<_>>(),
                )
            })
            .collect();
        let input = core::array::from_fn(|i| {
            core::array::from_fn(|c| Single::pack(&block(i + 69 * c + 71)))
        });
        let mut times: [Vec<_>; 2] = Default::default();
        let mut a = std::vec![[[0.;N];16];panels.len()];
        let mut b = a.clone();
        for rep in 0..24 {
            for m in [rep % 2, 1 - rep % 2] {
                let dst = if m == 0 { &mut a } else { &mut b };
                let start = Instant::now();
                for (p, y) in black_box(&panels).iter().zip(dst.iter_mut()) {
                    if m == 0 {
                        p.score_short::<N, false>(&input, y)
                    } else if B == 128 {
                        p.score_prefix(&input, y)
                    } else {
                        p.score_short::<N, true>(&input, y)
                    }
                }
                black_box(dst);
                if rep >= 4 {
                    times[m].push(start.elapsed().as_nanos());
                }
            }
            for (x, y) in a.as_flattened().iter().zip(b.as_flattened()) {
                assert_eq!(x.map(f32::to_bits), y.map(f32::to_bits));
            }
        }
        let ns = times.map(|mut v| {
            v.sort_unstable();
            (v[9] + v[10]) / 2
        });
        std::println!("panel_short blocks={B} cols={N} panels={count} old_wide_ns={ns:?}");
    }

    #[test]
    fn short_reductions_match_raw() {
        fn check<const N: usize>() {
            let raw: Vec<_> = (0..16 * 128).map(block).collect();
            let input: Vec<_> = (77..77 + N * 128).map(block).collect();
            let packed = core::array::from_fn(|k| {
                core::array::from_fn(|c| Single::pack(&input[c * 128 + k]))
            });
            let mut expected = [[0.; N]; 16];
            assert!(matvec_prefix::<N, N>(&raw, &input, &mut expected));
            let mut actual = [[f32::NAN; N]; 16];
            Panel16::<128>::pack(&raw).score_prefix(&packed, &mut actual);
            for (x, y) in actual.iter().zip(expected) {
                assert_eq!(x.map(f32::to_bits), y.map(f32::to_bits));
            }
        }
        check::<2>();
        check::<3>();
        check::<4>();
        check::<5>();
    }

    #[test]
    fn short_reductions_match() {
        short::<64, 3>(3);
        short::<64, 4>(3);
        short::<128, 3>(3);
        short::<128, 4>(3);
    }

    #[test]
    #[ignore = "single-thread short MTP reductions"]
    fn profile_short_reductions() {
        for _ in 0..3 {
            short::<64, 3>(768);
            short::<64, 4>(768);
            short::<128, 3>(128);
            short::<128, 4>(128);
        }
    }

    #[test]
    fn six_bits() {
        six::<8, 4, 8, 3>(7, 1);
        six::<16, 2, 16, 6>(3, 1);
        six::<64, 4, 16, 3>(3, 1);
        six::<64, 4, 16, 6>(3, 1);
        six::<128, 2, 16, 6>(3, 1);
        six::<256, 4, 16, 3>(3, 1);
    }
    #[test]
    #[ignore = "single-thread six-column Q8_0 projection timing"]
    fn profile_six() {
        six::<8, 4, 8, 3>(512, 42);
        six::<16, 2, 16, 6>(128, 42);
        six::<64, 2, 64, 6>(768, 14);
        six::<64, 4, 16, 3>(768, 14);
        six::<128, 2, 128, 6>(128, 22);
        six::<256, 4, 16, 3>(16, 32);
    }
    #[test]
    fn bitwise() {
        compare::<1>(5, 1);
        compare::<8>(12, 1);
        compare::<16>(17, 1);
        compare::<64>(16, 1);
        compare::<128>(4, 1);
    }
    #[test]
    #[ignore = "single-thread Q8_0 projection timing"]
    fn profile() {
        compare::<8>(512, 62);
        compare::<16>(128, 82);
        compare::<64>(8, 102);
        compare::<64>(768, 22);
        compare::<128>(128, 42);
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
#[inline(always)]
fn nano_pair<const N: usize>(w: &[[Block; 96]; 2], x: &[[Block; 96]; N]) -> [[f32; N]; 2] {
    use core::arch::aarch64::*;
    // Preserve the two independent even/odd sums used by rows_impl.
    unsafe {
        let mut sums = [[[vdupq_n_f32(0.); N]; 2]; 2];
        for k in 0..48 {
            for lane in 0..2 {
                let i = k * 2 + lane;
                let d = [native_scale(&w[0][i]), native_scale(&w[1][i])];
                for c in 0..N {
                    let a = &x[c][i];
                    let dx = native_scale(a);
                    for r in 0..2 {
                        let dot = vcvtq_f32_s32(partial_bytes(&w[r][i].values, &a.values));
                        sums[r][lane][c] = vfmaq_n_f32(sums[r][lane][c], dot, dx * d[r]);
                    }
                }
            }
        }
        sums.map(|[lo, hi]| core::array::from_fn(|c| vaddvq_f32(lo[c]) + vaddvq_f32(hi[c])))
    }
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512vnni",
    target_feature = "avx512vl",
    target_feature = "f16c",
    target_feature = "fma"
))]
#[inline(always)]
fn nano_pair<const N: usize>(w: &[[Block; 96]; 2], x: &[[Block; 96]; N]) -> [[f32; N]; 2] {
    use core::arch::x86_64::*;
    // Share the signed correction for each weight row across all columns.
    // Each vector load covers exactly one 32-byte Q8 block.
    unsafe {
        let mut sums = [[_mm256_setzero_ps(); N]; 2];
        for i in 0..96 {
            let weights: [_; 2] = core::array::from_fn(|r| {
                let b = &w[r][i];
                let wv = _mm256_loadu_si256(b.values.as_ptr().cast());
                (wv, b.bias(wv), b.factor())
            });
            for c in 0..N {
                let a = &x[c][i];
                let xv = _mm256_xor_si256(
                    _mm256_loadu_si256(a.values.as_ptr().cast()),
                    _mm256_set1_epi8(-128),
                );
                let dx = a.factor();
                for r in 0..2 {
                    let (wv, correction, d) = weights[r];
                    let dot = _mm256_cvtepi32_ps(_mm256_dpbusd_epi32(correction, xv, wv));
                    sums[r][c] = _mm256_fmadd_ps(dot, _mm256_set1_ps(dx * d), sums[r][c]);
                }
            }
        }
        sums.map(|row| {
            row.map(|v| {
                let a = _mm_add_ps(_mm256_extractf128_ps::<1>(v), _mm256_castps256_ps128(v));
                let b = _mm_add_ps(a, _mm_movehl_ps(a, a));
                _mm_cvtss_f32(_mm_add_ss(b, _mm_movehdup_ps(b)))
            })
        })
    }
}

/// A VM may mask AVX-512 even on a recent EPYC. Match the Rust object,
/// since C and Rust may have been built with different target flags.
#[no_mangle]
pub extern "C" fn qrox_nano_q8_enabled() -> bool {
    !cfg!(target_arch = "x86_64")
        || cfg!(all(
            target_feature = "avx512vnni",
            target_feature = "avx512vl",
            target_feature = "f16c",
            target_feature = "fma"
        ))
}

/// Prefer interleaving eight prepared DOT16 columns only on AMD family 1Ah.
/// Other CPUs keep the original layout unless the caller explicitly opts in.
#[no_mangle]
pub extern "C" fn qrox_dot16_default_input8() -> bool {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512vl",
        target_feature = "f16c",
        target_feature = "fma"
    ))]
    {
        return nano8::cpu() == nano8::Cpu::Amd1a;
    }
    #[allow(unreachable_code)]
    false
}

/// Nano and eight-column Qwen Q8 projections with variable input width. Use the fixed-width
/// kernel where available and share each remaining weight row across columns.
///
/// # Safety
/// w and x hold n*blocks and columns*blocks contiguous Q8_0 blocks.
/// y points to n exclusive writable floats at each column offset c*stride.
#[no_mangle]
pub unsafe extern "C" fn qrox_nano_wide(
    w: *const Block,
    x: *const Block,
    y: *mut f32,
    n: usize,
    columns: usize,
    stride: usize,
    blocks: usize,
) {
    if n == 0
        || n > stride
        || stride > 262144
        || !(1..=64).contains(&columns)
        || (columns > 8 && blocks != 96)
        || !(matches!(blocks, 24 | 48 | 96 | 128 | 384) || (blocks == 64 && columns >= 7))
    {
        return;
    }
    if columns > 8 {
        // 128 rows of Q8_0 occupy 408 KiB. Finish all activation panels
        // before moving on so a large head does not stream once per panel.
        for row in (0..n).step_by(128) {
            let rows = (n - row).min(128);
            for col in (0..columns).step_by(8) {
                qrox_nano_wide(
                    w.add(row * blocks),
                    x.add(col * blocks),
                    y.add(col * stride + row),
                    rows,
                    (columns - col).min(8),
                    stride,
                    blocks,
                );
            }
        }
        return;
    }
    if columns > 1 && blocks == 96 {
        return qrox_nano_project(w, x, y, n, columns, stride);
    }
    let weights = core::slice::from_raw_parts(w, n * blocks);
    let inputs = core::slice::from_raw_parts(x, columns * blocks);
    if columns == 1 {
        let out = core::slice::from_raw_parts_mut(y, n);
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512vnni",
            target_feature = "avx512vl",
            target_feature = "f16c",
            target_feature = "fma"
        ))]
        {
            if nano8::stream(nano8::cpu(), blocks, stride, n) {
                matvec_rows::<1>(weights, inputs, out);
                return;
            }
            if blocks == 96 {
                // The input slice holds one full 3072-element activation.
                return nano8::one(weights, &*x.cast::<[Block; 96]>(), out);
            }
            if n == 96 && nano8::one_extra(nano8::cpu(), weights, inputs, out) {
                return;
            }
        }
        // On M1 Pro long rows lose throughput with four concurrent streams.
        #[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
        match blocks {
            128 => matvec_rows::<2>(weights, inputs, out),
            96 | 384 => matvec_rows::<1>(weights, inputs, out),
            _ => matvec(weights, inputs, out),
        };
        #[cfg(not(all(target_arch = "aarch64", target_feature = "dotprod")))]
        matvec(weights, inputs, out);
        return;
    }
    #[inline(always)]
    unsafe fn project<const N: usize>(
        w: &[Block],
        x: &[Block],
        y: *mut f32,
        stride: usize,
        blocks: usize,
        n: usize,
    ) {
        // The dispatcher validated n complete rows and nonzero blocks.
        for i in 0..n {
            let row = w.get_unchecked(i * blocks..(i + 1) * blocks);
            let mut values = [0.; N];
            rows::<N>(x, row, &mut values);
            for (c, value) in values.into_iter().enumerate() {
                y.add(c * stride + i).write(value);
            }
        }
    }
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512vl",
        target_feature = "f16c",
        target_feature = "fma"
    ))]
    // Width 4096 also occurs in Nano, whose output stride is 3072.
    // For an odd batch paired_impl broadcasts the last input without
    // reading or writing an eighth column.
    match (blocks, columns, stride) {
        (64, 7, _) => return nano8::qwen_batch(weights, &*x.cast::<[[Block; 64]; 7]>(), y, stride),
        (64, 8, _) => return nano8::qwen_batch(weights, &*x.cast::<[[Block; 64]; 8]>(), y, stride),
        (128, 7, 2048) => {
            return nano8::qwen_batch(weights, &*x.cast::<[[Block; 128]; 7]>(), y, stride)
        }
        (128, 8, 2048) => {
            return nano8::qwen_batch(weights, &*x.cast::<[[Block; 128]; 8]>(), y, stride)
        }
        _ => {}
    }
    match columns {
        2 => project::<2>(weights, inputs, y, stride, blocks, n),
        3 => project::<3>(weights, inputs, y, stride, blocks, n),
        4 => project::<4>(weights, inputs, y, stride, blocks, n),
        5 => project::<5>(weights, inputs, y, stride, blocks, n),
        6 => project::<6>(weights, inputs, y, stride, blocks, n),
        7 => project::<7>(weights, inputs, y, stride, blocks, n),
        8 => {
            #[cfg(all(
                target_arch = "x86_64",
                target_feature = "avx512vnni",
                target_feature = "avx512vl",
                target_feature = "f16c",
                target_feature = "fma"
            ))]
            if n == 96 || (n == 768 && nano8::cpu() == nano8::Cpu::Amd19) {
                // 3072 output rows / 32 or 4 workers. Width and column count
                // were checked above, and the fixed 96-block case returned.
                match blocks {
                    24 => return nano8::extra::<24>(weights, x, y, stride),
                    48 => return nano8::extra::<48>(weights, x, y, stride),
                    128 => return nano8::extra::<128>(weights, x, y, stride),
                    384 => return nano8::extra::<384>(weights, x, y, stride),
                    _ => {}
                }
            }
            wide_split_eight(weights, inputs, y, n, stride, blocks);
        }
        _ => {}
    }
}

unsafe fn wide_split_eight(
    weights: &[Block],
    inputs: &[Block],
    y: *mut f32,
    n: usize,
    stride: usize,
    blocks: usize,
) {
    // Keep both passes over the same row close together in L1.
    for i in 0..n {
        let row = weights.get_unchecked(i * blocks..(i + 1) * blocks);
        for half in 0..2 {
            let x = inputs.get_unchecked(half * 4 * blocks..(half + 1) * 4 * blocks);
            let mut values = [0.; 4];
            rows::<4>(x, row, &mut values);
            for (c, value) in values.into_iter().enumerate() {
                y.add((half * 4 + c) * stride + i).write(value);
            }
        }
    }
}

/// Project a worker's Nano 3072-wide Q8 rows into column-major output.
/// Keep the input columns hot and read each 3072-wide Q8_0 row once.
///
/// # Safety
/// w and x contain n*96 and columns*96 contiguous blocks, respectively.
/// y points to this worker's first row. For each column, the n outputs at
/// y + column*stride must be disjoint, aligned, and exclusively writable.
#[no_mangle]
pub unsafe extern "C" fn qrox_nano_project(
    w: *const Block,
    x: *const Block,
    y: *mut f32,
    n: usize,
    columns: usize,
    stride: usize,
) {
    const K: usize = 96;
    if n == 0 || n > stride || stride > 262144 || !(2..=8).contains(&columns) {
        return;
    }
    let weights = core::slice::from_raw_parts(w, n * K);
    let inputs = core::slice::from_raw_parts(x, columns * K);
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512vl",
        target_feature = "f16c",
        target_feature = "fma"
    ))]
    if n >= 24 {
        let model = nano8::cpu();
        if !model.use_pairs(columns, n) {
            return nano_split(weights, inputs, y, columns, stride);
        }
        // Each arm matches the number of complete contiguous input columns.
        match columns {
            2 => return nano8::project::<2>(model, weights, x, y, stride),
            3 => return nano8::project::<3>(model, weights, x, y, stride),
            4 => return nano8::project::<4>(model, weights, x, y, stride),
            5 => return nano8::project::<5>(model, weights, x, y, stride),
            6 => return nano8::project::<6>(model, weights, x, y, stride),
            7 => return nano8::project::<7>(model, weights, x, y, stride),
            8 => return nano8::project::<8>(model, weights, x, y, stride),
            _ => {}
        }
    }
    nano_split(weights, inputs, y, columns, stride);
}

unsafe fn nano_split(
    weights: &[Block],
    inputs: &[Block],
    y: *mut f32,
    columns: usize,
    stride: usize,
) {
    const K: usize = 96;
    #[inline(always)]
    unsafe fn project<const N: usize>(w: &[Block], x: &[Block], y: *mut f32, stride: usize) {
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
        let (w, y) = if N <= 4 {
            let (tiles, tail) = w.as_chunks::<{ 2 * K }>();
            // Each tile and input contains exactly 2 or N contiguous K-block rows.
            let inputs = &*x.as_ptr().cast::<[[Block; K]; N]>();
            for (i, tile) in tiles.iter().enumerate() {
                let pair = &*tile.as_ptr().cast::<[[Block; K]; 2]>();
                let [a, b] = nano_pair(pair, inputs);
                for c in 0..N {
                    y.add(c * stride + 2 * i).write(a[c]);
                    y.add(c * stride + 2 * i + 1).write(b[c]);
                }
            }
            (tail, y.add(tiles.len() * 2))
        } else {
            (w, y)
        };
        for (i, row) in w.chunks_exact(K).enumerate() {
            let mut values = [0.; N];
            rows::<N>(x, row, &mut values);
            for (c, value) in values.into_iter().enumerate() {
                y.add(c * stride + i).write(value);
            }
        }
    }
    match columns {
        2 => project::<2>(weights, inputs, y, stride),
        3 => project::<3>(weights, inputs, y, stride),
        4 => project::<4>(weights, inputs, y, stride),
        5 => project::<5>(weights, inputs, y, stride),
        6 => project::<6>(weights, inputs, y, stride),
        7 => project::<7>(weights, inputs, y, stride),
        8 => {
            // Four accumulators per pass avoid spilling a wide activation tile.
            // Keep the standalone ggml object independent of slice_index_fail.
            let Some((lo, hi)) = inputs.split_at_checked(4 * K) else {
                return;
            };
            for (i, tile) in weights.chunks(4 * K).enumerate() {
                project::<4>(tile, lo, y.add(4 * i), stride);
                project::<4>(tile, hi, y.add(4 * i + 4 * stride), stride);
            }
        }
        _ => {}
    }
}

#[cfg(test)]
#[test]
fn nano_head_worker_columns() {
    extern crate std;
    let blocks: [Block; 96 * 8] = core::array::from_fn(|i| Block {
        scale: (0x2000u16 + (i % 127) as u16).to_le_bytes(),
        values: core::array::from_fn(|k| (i * 57 + k * 31) as i8),
    });
    for stride in [768, 1536, 3072, 4096, 4608, 9216, 262144] {
        let mut dst = std::vec![f32::NAN;stride*8];
        for n in 2..=8 {
            let w = &blocks[..96 * 7];
            unsafe {
                qrox_nano_project(
                    w.as_ptr(),
                    blocks.as_ptr(),
                    dst.as_mut_ptr().add(7),
                    7,
                    n,
                    stride,
                )
            }
            for (c, col) in dst.chunks_exact(stride).enumerate() {
                assert!(col[6].is_nan() && col[14].is_nan());
                if c >= n {
                    assert!(col[7..14].iter().all(|v| v.is_nan()));
                    continue;
                }
                let mut expected = [0.; 7];
                assert!(matvec(w, &blocks[c * 96..(c + 1) * 96], &mut expected));
                assert_eq!(&col[7..14], &expected);
            }
        }
    }
}

#[cfg(test)]
#[test]
fn nano_panels_keep_worker_boundaries() {
    extern crate std;
    let data: std::vec::Vec<Block> = (0..96 * 133)
        .map(|i| Block {
            scale: (0x2000u16 + (i % 127) as u16).to_le_bytes(),
            values: core::array::from_fn(|j| (i * 57 + j * 31) as i8),
        })
        .collect();
    let mut expected = std::vec![-1.; 64 * 139];
    for columns in [9, 14, 16, 31, 32, 40, 63, 64] {
        let mut actual = std::vec![-1.; 64 * 139];
        unsafe {
            qrox_nano_wide(
                data.as_ptr(),
                data.as_ptr(),
                actual.as_mut_ptr().add(2),
                133,
                columns,
                139,
                96,
            );
            for c in (0..columns).step_by(8) {
                qrox_nano_wide(
                    data.as_ptr(),
                    data.as_ptr().add(c * 96),
                    expected.as_mut_ptr().add(2 + c * 139),
                    133,
                    (columns - c).min(8),
                    139,
                    96,
                );
            }
        }
        assert!(actual
            .iter()
            .zip(&expected)
            .all(|(a, b)| a.to_bits() == b.to_bits()));
    }
}

#[test]
fn nano_wide_matches_independent_columns() {
    extern crate std;
    let data: std::vec::Vec<Block> = (0..384 * 8)
        .map(|i| Block {
            scale: (0x2000u16 + (i % 127) as u16).to_le_bytes(),
            values: core::array::from_fn(|j| (i * 57 + j * 31) as i8),
        })
        .collect();
    // Odd worker size, nonzero row offset and canaries across the
    // untouched column and adjacent workers of a Qwen 4096x2048 projection.
    for columns in [7, 8] {
        let mut actual = std::vec![-1.0f32;8*2048];
        let mut expected = actual.clone();
        unsafe {
            qrox_nano_wide(
                data.as_ptr(),
                data.as_ptr(),
                actual.as_mut_ptr().add(37),
                7,
                columns,
                2048,
                128,
            );
        }
        for c in 0..columns {
            assert!(matvec(
                &data[..7 * 128],
                &data[c * 128..(c + 1) * 128],
                &mut expected[c * 2048 + 37..c * 2048 + 44]
            ));
        }
        assert!(actual
            .iter()
            .zip(expected)
            .all(|(a, b)| a.to_bits() == b.to_bits()));
    }
    for blocks in [24, 48, 64, 96, 128, 384] {
        for columns in 1..=8 {
            if blocks == 64 && columns < 7 {
                continue;
            }
            let mut actual = [-1.; 8 * 11];
            let mut expected = actual;
            unsafe {
                qrox_nano_wide(
                    data.as_ptr(),
                    data.as_ptr(),
                    actual.as_mut_ptr().add(2),
                    7,
                    columns,
                    11,
                    blocks,
                )
            }
            for c in 0..columns {
                assert!(matvec(
                    &data[..7 * blocks],
                    &data[c * blocks..(c + 1) * blocks],
                    &mut expected[c * 11 + 2..c * 11 + 9]
                ));
            }
            assert_eq!(actual.map(f32::to_bits), expected.map(f32::to_bits));
        }
    }
}

/// Return the AMD family shared by the Nano launcher and Q8 dispatch.
/// Callers check the required instruction set separately.
pub fn nano_amd_family() -> Option<u32> {
    #[cfg(target_arch = "x86_64")]
    {
        use core::arch::x86_64::__cpuid;
        let id = __cpuid(0);
        if id.eax >= 1
            && [id.ebx, id.edx, id.ecx]
                .map(u32::to_le_bytes)
                .as_flattened()
                == b"AuthenticAMD"
        {
            let sig = __cpuid(1).eax;
            if (sig >> 8) & 15 == 15 {
                return Some(15 + ((sig >> 20) & 255));
            }
        }
    }
    None
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512vnni",
    target_feature = "avx512vl",
    target_feature = "f16c",
    target_feature = "fma"
))]
#[allow(dead_code)]
#[inline]
pub(crate) fn nano_raw4_cpu(allow_19h: bool) -> bool {
    match nano8::cpu() {
        nano8::Cpu::Amd19 => allow_19h,
        nano8::Cpu::Amd1a => true,
        _ => false,
    }
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512vnni",
    target_feature = "avx512vl",
    target_feature = "f16c",
    target_feature = "fma"
))]
mod nano8;

#[cfg(test)]
#[test]
#[ignore = "synthetic Nano Q8 head, one worker"]
fn nano_profile_panels() {
    extern crate std;
    use std::{hint::black_box, time::Instant, vec};
    const ROWS: usize = 8192;
    let data: std::vec::Vec<Block> = (0..96 * ROWS)
        .map(|i| Block {
            scale: (0x2000u16 + (i % 127) as u16).to_le_bytes(),
            values: core::array::from_fn(|j| (i * 57 + j * 31) as i8),
        })
        .collect();
    let mut y = vec![0.; ROWS * 64];
    for columns in [16, 32, 56, 64] {
        let mut samples = [[0; 5]; 2];
        for trial in 0..6 {
            for mode in [trial % 2, 1 - trial % 2] {
                let step = if mode == 0 { 8 } else { columns };
                let start = Instant::now();
                for c in (0..columns).step_by(step) {
                    // Both panels are complete. The final write is at ROWS * columns - 1.
                    unsafe {
                        qrox_nano_wide(
                            data.as_ptr(),
                            data.as_ptr().add(c * 96),
                            y.as_mut_ptr().add(c * ROWS),
                            ROWS,
                            step,
                            ROWS,
                            96,
                        );
                    }
                }
                black_box(&y);
                if trial > 0 {
                    samples[mode][trial - 1] = start.elapsed().as_micros();
                }
            }
        }
        for series in &mut samples {
            series.sort_unstable();
        }
        std::println!(
            "cols={columns} separate_us={} panel_us={}",
            samples[0][2],
            samples[1][2]
        );
    }
}

#[no_mangle]
pub extern "C" fn qrox_head16_available() -> bool {
    cfg!(all(
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512vl",
        target_feature = "f16c",
        target_feature = "fma"
    ))
}

// Specialize the inner loops for each Nano projection width.
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512vnni",
    target_feature = "avx512vl",
    target_feature = "f16c",
    target_feature = "fma"
))]
macro_rules! nano_width {
    ($blocks:expr, $b:ident, $body:block) => {
        match $blocks {
            24 => {
                const $b: usize = 24;
                $body
            }
            48 => {
                const $b: usize = 48;
                $body
            }
            96 => {
                const $b: usize = 96;
                $body
            }
            128 => {
                const $b: usize = 128;
                $body
            }
            384 => {
                const $b: usize = 384;
                $body
            }
            _ => return false,
        }
    };
}

/// # Safety
/// src and dst are disjoint matrices of rows × blocks. dst is writable,
/// 32-byte aligned, and retains the same number of bytes as the source.
#[no_mangle]
#[allow(unused_variables)]
pub unsafe extern "C" fn qrox_head16_pack_layout(
    src: *const Block,
    dst: *mut u8,
    rows: usize,
    blocks: usize,
    lanes: bool,
) -> bool {
    if rows == 0 || rows > 262144 || rows % 16 != 0 || dst as usize % 32 != 0 {
        return false;
    }
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512vl",
        target_feature = "f16c",
        target_feature = "fma"
    ))]
    nano_width!(blocks, B, {
        // Initialize before borrowing the new backend allocation as panels.
        dst.write_bytes(0, rows * B * 34);
        nano8::head16::pack::<B>(
            core::slice::from_raw_parts(src, rows * B),
            core::slice::from_raw_parts_mut(dst.cast(), rows / 16),
            lanes,
        );
        return true;
    });
    #[allow(unreachable_code)]
    false
}

/// # Safety
/// w points at rows of packed head16 weights, x at one complete activation,
/// and y at rows writable floats disjoint from both. lanes must match packing.
#[no_mangle]
#[allow(unused_variables)]
pub unsafe extern "C" fn qrox_head16_mv_layout(
    w: *const u8,
    x: *const Block,
    y: *mut f32,
    rows: usize,
    blocks: usize,
    lanes: bool,
) -> bool {
    if rows == 0 || rows > 262144 || rows % 16 != 0 || w as usize % 32 != 0 {
        return false;
    }
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512vl",
        target_feature = "f16c",
        target_feature = "fma"
    ))]
    nano_width!(blocks, B, {
        nano8::head16::project(
            core::slice::from_raw_parts(w.cast(), rows / 16),
            &*x.cast::<[Block; B]>(),
            core::slice::from_raw_parts_mut(y, rows),
            lanes,
        );
        return true;
    });
    #[allow(unreachable_code)]
    false
}

/// # Safety
/// As for qrox_head16_mv_layout, with two contiguous activation columns and
/// two disjoint output columns separated by stride floats.
#[no_mangle]
#[allow(unused_variables)]
pub unsafe extern "C" fn qrox_head16_pair_layout(
    w: *const u8,
    x: *const Block,
    y: *mut f32,
    rows: usize,
    stride: usize,
    blocks: usize,
    lanes: bool,
) -> bool {
    if rows == 0 || rows > 262144 || rows % 16 != 0 || w as usize % 32 != 0 || stride < rows {
        return false;
    }
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512vl",
        target_feature = "f16c",
        target_feature = "fma"
    ))]
    nano_width!(blocks, B, {
        nano8::head16::project_batch::<2, B>(
            core::slice::from_raw_parts(w.cast(), rows / 16),
            [&*x.cast(), &*x.add(B).cast()],
            [
                core::slice::from_raw_parts_mut(y, rows),
                core::slice::from_raw_parts_mut(y.add(stride), rows),
            ],
            lanes,
        );
        return true;
    });
    #[allow(unreachable_code)]
    false
}

// Callers using the original ABI always use the row-pair layout.
/// # Safety
/// Same buffers and alignment as qrox_head16_pack_layout.
#[no_mangle]
pub unsafe extern "C" fn qrox_head16_pack(
    src: *const Block,
    dst: *mut u8,
    rows: usize,
    blocks: usize,
) -> bool {
    qrox_head16_pack_layout(src, dst, rows, blocks, false)
}

/// # Safety
/// Same buffers as qrox_head16_mv_layout with weights from qrox_head16_pack.
#[no_mangle]
pub unsafe extern "C" fn qrox_head16_mv(
    w: *const u8,
    x: *const Block,
    y: *mut f32,
    rows: usize,
    blocks: usize,
) -> bool {
    qrox_head16_mv_layout(w, x, y, rows, blocks, false)
}

/// # Safety
/// Same buffers as qrox_head16_pair_layout with weights from qrox_head16_pack.
#[no_mangle]
pub unsafe extern "C" fn qrox_head16_pair(
    w: *const u8,
    x: *const Block,
    y: *mut f32,
    rows: usize,
    stride: usize,
    blocks: usize,
) -> bool {
    qrox_head16_pair_layout(w, x, y, rows, stride, blocks, false)
}

/// # Safety
/// src and dst are disjoint, rows*blocks Q8 blocks each. dst is 32-byte aligned.
#[no_mangle]
#[allow(unused_variables)]
pub unsafe extern "C" fn qrox_dot16_pack(
    src: *const Block,
    dst: *mut u8,
    rows: usize,
    blocks: usize,
) -> bool {
    if rows == 0
        || rows > 262144
        || rows % 16 != 0
        || dst as usize % 32 != 0
        || !matches!(blocks, 24 | 48 | 96 | 128 | 384)
    {
        return false;
    }
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512vl",
        target_feature = "f16c",
        target_feature = "fma"
    ))]
    {
        nano8::dot16::pack(src, dst, rows, blocks);
        return true;
    }
    #[allow(unreachable_code)]
    false
}

/// Aligned Q8 activation with the conversion and correction shared across rows.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct DotInput {
    values: [i8; 32],
    scale: f32,
    bias: i32,
}
const _: () =
    assert!(core::mem::size_of::<DotInput>() == 40 && core::mem::align_of::<DotInput>() == 4);

/// # Safety
/// x and dst are disjoint spans of n blocks and n writable DotInputs.
#[no_mangle]
pub unsafe extern "C" fn qrox_dot16_prepare(x: *const Block, dst: *mut DotInput, n: usize) {
    prepare_dot::<1>(x, dst, n);
}

/// # Safety
/// The caller owns n input blocks and n every-eighth output slots
/// beginning at dst. Other shards may write the intervening slots.
#[no_mangle]
pub unsafe extern "C" fn qrox_dot16_prepare8(x: *const Block, dst: *mut DotInput, n: usize) {
    prepare_dot::<8>(x, dst, n);
}

/// # Safety
/// The caller owns n input blocks and n output slots at stride cols,
/// starting at dst. Other workers may write the intervening slots.
#[no_mangle]
pub unsafe extern "C" fn qrox_dot16_prepare_short(
    x: *const Block,
    dst: *mut DotInput,
    n: usize,
    cols: usize,
) -> bool {
    match cols {
        1 => prepare_dot::<1>(x, dst, n),
        2 => prepare_dot::<2>(x, dst, n),
        3 => prepare_dot::<3>(x, dst, n),
        4 => prepare_dot::<4>(x, dst, n),
        5 => prepare_dot::<5>(x, dst, n),
        6 => prepare_dot::<6>(x, dst, n),
        7 => prepare_dot::<7>(x, dst, n),
        _ => return false,
    }
    true
}

#[inline(always)]
unsafe fn prepare_dot<const STEP: usize>(x: *const Block, dst: *mut DotInput, n: usize) {
    for i in 0..n {
        let b = &*x.add(i);
        let sum = b.values.iter().map(|&v| v as i32).sum::<i32>();
        dst.add(i * STEP).write(DotInput {
            values: b.values,
            scale: b.factor(),
            bias: -128 * sum,
        });
    }
}

#[inline]
fn valid_dot16(w: *const u8, rows: usize, stride: usize, blocks: usize, cols: usize) -> bool {
    rows != 0
        && rows % 16 == 0
        && rows <= stride
        && stride <= 262144
        && w as usize % 32 == 0
        && matches!(blocks, 24 | 48 | 96 | 128 | 384)
        && cols != 0
}

/// # Safety
/// w holds packed rows, x holds cols*blocks prepared activations and y
/// holds cols disjoint writable spans of rows floats at stride.
#[no_mangle]
#[allow(unused_variables)]
pub unsafe extern "C" fn qrox_dot16_ready(
    w: *const u8,
    x: *const DotInput,
    y: *mut f32,
    rows: usize,
    stride: usize,
    blocks: usize,
    cols: usize,
) -> bool {
    if !valid_dot16(w, rows, stride, blocks, cols) {
        return false;
    }
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512vl",
        target_feature = "f16c",
        target_feature = "fma"
    ))]
    {
        nano8::dot16::ready_output(w, x, y, rows, stride, blocks, cols);
        return true;
    }
    #[allow(unreachable_code)]
    false
}

/// # Safety
/// w holds packed rows, x holds cols*blocks prepared activations in groups of eight followed by a compact interleaved tail. y
/// holds cols disjoint writable spans of rows floats at stride.
#[no_mangle]
#[allow(unused_variables)]
pub unsafe extern "C" fn qrox_dot16_panels8(
    w: *const u8,
    x: *const DotInput,
    y: *mut f32,
    rows: usize,
    stride: usize,
    blocks: usize,
    cols: usize,
) -> bool {
    if !(2..=256).contains(&cols) || !valid_dot16(w, rows, stride, blocks, cols) {
        return false;
    }
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512vl",
        target_feature = "f16c",
        target_feature = "fma"
    ))]
    {
        nano8::dot16::interleaved(w, x, y, rows, stride, blocks, cols);
        return true;
    }
    #[allow(unreachable_code)]
    false
}

/// # Safety
/// x and bias are disjoint arrays of n blocks and n writable integers.
#[no_mangle]
pub unsafe extern "C" fn qrox_dot16_bias(x: *const Block, bias: *mut i32, n: usize) {
    for i in 0..n {
        let sum = (*x.add(i)).values.iter().map(|&v| v as i32).sum::<i32>();
        bias.add(i).write(-128 * sum);
    }
}

/// # Safety
/// w contains rows packed by qrox_dot16_pack. x and bias contain cols*blocks
/// entries, y holds cols disjoint writable spans of rows floats at stride.
#[no_mangle]
#[allow(unused_variables)]
pub unsafe extern "C" fn qrox_dot16(
    w: *const u8,
    x: *const Block,
    bias: *const i32,
    y: *mut f32,
    rows: usize,
    stride: usize,
    blocks: usize,
    cols: usize,
) -> bool {
    if !valid_dot16(w, rows, stride, blocks, cols) {
        return false;
    }
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512vl",
        target_feature = "f16c",
        target_feature = "fma"
    ))]
    {
        nano8::dot16::project(w, x, bias, y, rows, stride, blocks, cols);
        return true;
    }
    #[allow(unreachable_code)]
    false
}

/// Decode one Q8_0 block, for embedding rows rather than matrix products.
pub fn decode(w: &[u8; 34]) -> [f32; 32] {
    let d = half([w[0], w[1]]);
    core::array::from_fn(|i| d * w[2 + i] as i8 as f32)
}

#[test]
fn embedding_row_keeps_signs() {
    let mut w = [0; 34];
    w[..2].copy_from_slice(&0x3800u16.to_le_bytes());
    w[2] = 127;
    w[33] = -128i8 as u8;
    let x = decode(&w);
    assert_eq!([x[0], x[1], x[31]], [63.5, 0., -64.]);
}

/// # Safety
/// w spans tiles * blocks unpaired 16-row panels. x holds blocks * cols
/// interleaved dense Input records. Each column of y has tiles * 16 writable
/// floats with no overlap. Caller checks qrox_head16_available before packing.
#[no_mangle]
#[allow(unused_variables)]
pub unsafe extern "C" fn qrox_packed_batch(
    w: *const u8,
    x: *const DotInput,
    y: *mut f32,
    tiles: usize,
    stride: usize,
    blocks: usize,
    cols: usize,
) {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512vl",
        target_feature = "f16c",
        target_feature = "fma"
    ))]
    nano8::dot16::packed_batch(w, x, y, tiles, stride, blocks, cols);
}
