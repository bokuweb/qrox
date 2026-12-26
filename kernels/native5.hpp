#pragma once
#include "ggml-cpu.h"

namespace qrox {
// Project one row in GGUF order. Two adjacent 32-value groups fill a ZMM.
// The same unpacked weights serve up to eight routed inputs.
template<int N, class Block> inline void native_dot(const Block *w,int nb,const block_q8_K *const *ys,float *const *outs,int row) {
#if QROX_VNNI
    static_assert(std::is_same_v<Block,block_q4_K> || std::is_same_v<Block,block_q5_K>);
    __m256 sums[N];
    float bias[N]={};
    for(auto &s:sums) s=_mm256_setzero_ps();
    for(int i=0;i<nb;++i) {
        const auto &b=w[i];
        auto header=_mm_loadu_si128((const __m128i*)&b);
        auto first=_mm_srli_si128(header,4);
        auto last=_mm_shuffle_epi32(header,0xff);
        auto nib=_mm_blend_epi16(last,_mm_srli_epi16(last,4),0xcc);
        auto upper=_mm_or_si128(_mm_and_si128(nib,_mm_set1_epi8(15)),
                                _mm_and_si128(_mm_srli_epi16(first,2),_mm_set1_epi8(48)));
        auto decoded=_mm_unpacklo_epi32(_mm_and_si128(first,_mm_set1_epi8(63)),upper);
        auto mins=_mm256_cvtepu8_epi16(_mm_unpackhi_epi8(decoded,decoded));
        auto scales=_mm512_cvtepu8_epi32(decoded);
        __m512i high;
        if constexpr(std::is_same_v<Block,block_q5_K>) high=_mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i*)b.qh));
        __m512i acc[N];
        for(auto &a:acc) a=_mm512_setzero_si512();
        #if defined(__GNUC__) && !defined(__clang__)
        #pragma GCC unroll 4
        #endif
        for(int j=0;j<4;++j) {
            auto low=_mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i*)(b.qs+32*j)));
            auto bits=_mm512_mask_blend_epi32(0xff00,_mm512_set1_epi8(1<<(2*j)),_mm512_set1_epi8(2<<(2*j)));
            auto q=_mm512_and_si512(_mm512_mask_srli_epi16(low,0xffff0000,low,4),_mm512_set1_epi8(15));
            if constexpr(std::is_same_v<Block,block_q5_K>) q=_mm512_mask_add_epi8(q,_mm512_test_epi8_mask(high,bits),q,_mm512_set1_epi8(16));
            auto idx=_mm512_mask_blend_epi32(0xff00,_mm512_set1_epi32(2*j),_mm512_set1_epi32(2*j+1));
            auto sc=_mm512_permutexvar_epi32(idx,scales);
            for(int t=0;t<N;++t) {
                auto x=_mm512_loadu_si512(ys[t][i].qs+64*j);
                auto d=_mm512_dpbusd_epi32(_mm512_setzero_si512(),q,x);
                acc[t]=_mm512_dpwssd_epi32(acc[t],d,sc);
            }
        }
        uint16_t d,dm;
        std::memcpy(&d,&b,2);
        std::memcpy(&dm,(const char*)&b+2,2);
        for(int t=0;t<N;++t) {
            const auto &y=ys[t][i];
            auto v=_mm256_add_epi32(_mm512_castsi512_si256(acc[t]),_mm512_extracti64x4_epi64(acc[t],1));
            sums[t]=_mm256_fmadd_ps(_mm256_set1_ps(fp32(d)*y.d),_mm256_cvtepi32_ps(v),sums[t]);
            auto corr=_mm256_madd_epi16(mins,_mm256_loadu_si256((const __m256i*)y.bsums));
            auto s=_mm_add_epi32(_mm256_castsi256_si128(corr),_mm256_extracti128_si256(corr,1));
            s=_mm_hadd_epi32(s,s);
            bias[t]-=(fp32(dm)*y.d)*float(_mm_cvtsi128_si32(_mm_hadd_epi32(s,s)));
        }
    }
    for(int t=0;t<N;++t) {
        alignas(32) float v[8];
        _mm256_store_ps(v,sums[t]);
        outs[t][row]=reduce8(v)+bias[t];
    }
#else
    for(int t=0;t<N;++t)
        ggml_get_type_traits_cpu(std::is_same_v<Block,block_q4_K>?GGML_TYPE_Q4_K:GGML_TYPE_Q5_K)->vec_dot(nb*256,outs[t]+row,0,w,0,ys[t],0,1);
#endif
}
}
