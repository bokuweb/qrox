#pragma once
#include <immintrin.h>
namespace qrox {
// Decode both rows in parallel. Per 128-bit lane the first eight output
// bytes are scales, the next eight are minimums, in GGUF group order.
inline __m256i unpack_meta(const Pair::Meta *m) {
    const auto raw=_mm256_loadu_si256((const __m256i*)m);
    const auto first=_mm256_srli_si256(raw,4);
    const auto last=_mm256_shuffle_epi32(raw,0xff);
    const auto nibbles=_mm256_blend_epi32(last,_mm256_srli_epi16(last,4),0xaa);
    const auto upper=_mm256_or_si256(_mm256_and_si256(nibbles,_mm256_set1_epi8(15)),
        _mm256_and_si256(_mm256_srli_epi16(first,2),_mm256_set1_epi8(48)));
    return _mm256_unpacklo_epi32(_mm256_and_si256(first,_mm256_set1_epi8(63)),upper);
}
}
