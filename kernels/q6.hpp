#pragma once
#include "q5.hpp"

namespace qrox {
// Two rows share each activation vector. Keep both high bits compressed.
struct Pair6 {
    uint8_t low[4][64], high[2][64];
    int8_t scales[32];
    uint16_t d[2];
};
static_assert(sizeof(Pair6)==2*sizeof(block_q6_K));
inline void pack(Pair6 *dst,const block_q6_K *src,int rows,int nb) {
    for(int r=0;r<rows;r+=2) for(int i=0;i<nb;++i) {
        auto &p=dst[(r/2)*nb+i];
        for(int l=0;l<2;++l) {
            const auto &b=src[(r+l)*nb+i];
            for(int j=0;j<4;++j) std::memcpy(p.low[j]+32*l,b.ql+32*j,32);
            for(int j=0;j<2;++j) std::memcpy(p.high[j]+32*l,b.qh+32*j,32);
            std::memcpy(p.scales+16*l,b.scales,16);
            std::memcpy(p.d+l,&b.d,2);
        }
    }
}

template<int N> inline void dot(const Pair6 *p,int nb,const block_q8_K *const *ys,float *const *outs,int row) {
#if QROX_VNNI
    __m512 sums[N];
    for(int t=0;t<N;++t) sums[t]=_mm512_setzero_ps();
    // Each 16-element scale serves four consecutive VNNI int32 lanes.
    const auto idx=_mm512_set_epi32(17,17,17,17,16,16,16,16,1,1,1,1,0,0,0,0);
    for(int i=0;i<nb;++i) {
        const auto &b=p[i];
        const auto scales=_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i*)b.scales));
        __m512i acc[N];
        for(int t=0;t<N;++t) {
            const auto bs=_mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i*)ys[t][i].bsums));
            // Subtract 32 times the scaled input sum before floating point conversion.
            acc[t]=_mm512_slli_epi32(_mm512_madd_epi16(_mm512_sub_epi16(_mm512_setzero_si512(),scales),bs),5);
        }
        for(int h=0;h<2;++h) {
            const auto high=_mm512_loadu_si512(b.high[h]);
            for(int j=0;j<4;++j) {
                const int g=4*h+j;
                auto lo=_mm512_loadu_si512(b.low[2*h+j%2]);
                if(j>=2) lo=_mm512_srli_epi16(lo,4);
                auto hi=j==3 ? _mm512_srli_epi16(high,2) :
                    _mm512_sll_epi16(high,_mm_cvtsi32_si128(4-2*j));
                auto q=_mm512_or_si512(_mm512_and_si512(lo,_mm512_set1_epi8(15)),
                                       _mm512_and_si512(hi,_mm512_set1_epi8(48)));
                const auto sc=_mm512_maskz_permutexvar_epi16(0x55555555,
                    _mm512_add_epi32(idx,_mm512_set1_epi32(2*g)),scales);
                for(int t=0;t<N;++t) {
                    auto x=_mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i*)(ys[t][i].qs+32*g)));
                    // 4 * 63 * 128 fits int16. High words multiply by zero.
                    auto d=_mm512_dpbusd_epi32(_mm512_setzero_si512(),q,x);
                    acc[t]=_mm512_dpwssd_epi32(acc[t],d,sc);
                }
            }
        }
        for(int t=0;t<N;++t) {
            float d=ys[t][i].d;
            auto factor=_mm512_mask_blend_ps(0xff00,_mm512_set1_ps(fp32(b.d[0])*d),_mm512_set1_ps(fp32(b.d[1])*d));
            sums[t]=_mm512_fmadd_ps(factor,_mm512_cvtepi32_ps(acc[t]),sums[t]);
        }
    }
    for(int t=0;t<N;++t) {
        alignas(64) float v[16];
        _mm512_store_ps(v,sums[t]);
        for(int l=0;l<2;++l) outs[t][row+l]=reduce8(v+8*l);
    }
#else
    for(int t=0;t<N;++t) for(int l=0;l<2;++l) {
        float sum=0;
        for(int i=0;i<nb;++i) {
            int acc=0;
            for(int a=0;a<256;++a) {
                int g=a/32, k=32*l+a%32;
                int lo=(p[i].low[g/4*2+g%2][k]>>(g%4/2*4))&15;
                int hi=(p[i].high[g/4][k]>>(g%4*2))&3;
                acc+=(lo+16*hi-32)*p[i].scales[16*l+a/16]*ys[t][i].qs[a];
            }
            sum+=float(acc)*(fp32(p[i].d[l])*ys[t][i].d);
        }
        outs[t][row+l]=sum;
    }
#endif
}
}
