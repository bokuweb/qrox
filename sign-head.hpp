#pragma once
#include <cstdint>
#include <algorithm>
#include <cmath>
#if defined(__AVX512VPOPCNTDQ__)
#include <immintrin.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace qrox_sign {
constexpr int width=2048;
struct Bits { uint64_t b[width/64]; };

inline void encode(const float *x,Bits *input) {
    float norm=0;
    for(int j=0;j<width;++j) norm+=x[j]*x[j];
    const float gain=norm>0 ? 2.5f/std::sqrt(norm/width) : 0;
    for(int j=0;j<width;++j) {
        int code=int(std::clamp(gain*x[j]+8,0.f,15.f));
        for(int p=0;p<4;++p)
            input[p].b[j/64]|=uint64_t((code>>p)&1)<<(j%64);
    }
}

// A 4-bit unsigned activation code c represents 2*c-15. Each plane
// contributes a signed binary dot weighted by its power of two.
inline int reference(const Bits &row,const Bits *input) {
    int distance=0;
    for(int p=0;p<4;++p)
        for(int j=0;j<32;++j)
            distance+=__builtin_popcountll(row.b[j]^input[p].b[j])<<p;
    return width*15-2*distance;
}

inline int dot(const Bits &row,const Bits *input) {
#if defined(__AVX512VPOPCNTDQ__)
    __m512i sums[4]={};
    for(int j=0;j<32;j+=8) {
        const auto w=_mm512_loadu_si512(row.b+j);
        for(int p=0;p<4;++p) {
            auto v=_mm512_xor_si512(w,_mm512_loadu_si512(input[p].b+j));
            sums[p]=_mm512_add_epi64(sums[p],_mm512_popcnt_epi64(v));
        }
    }
    auto total=sums[3];
    for(int p=2;p>=0;--p)
        total=_mm512_add_epi64(sums[p],_mm512_slli_epi64(total,1));
    return width*15-2*int(_mm512_reduce_add_epi64(total));
#elif defined(__aarch64__)
    // At most 16*8 bits per byte lane before the widening reduction.
    uint8x16_t sums[4]={};
    for(int j=0;j<32;j+=2) {
        auto w=vld1q_u64(row.b+j);
        for(int p=0;p<4;++p) {
            auto v=veorq_u64(w,vld1q_u64(input[p].b+j));
            sums[p]=vaddq_u8(sums[p],vcntq_u8(vreinterpretq_u8_u64(v)));
        }
    }
    int distance=0;
    for(int p=0;p<4;++p) distance+=vaddlvq_u8(sums[p])<<p;
    return width*15-2*distance;
#else
    return reference(row,input);
#endif
}
}
