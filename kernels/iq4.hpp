#pragma once
#include "q5.hpp"

namespace qrox {
// Each 64-byte load contains two groups per row, one group per nibble.
struct PairIQ {
    uint8_t codes[4][64];
    uint16_t d[2], high[2];
    uint8_t low[2][4];
    int scale(int l,int g) const {
        return (((low[l][g/2]>>(4*(g%2)))&15) | (((high[l]>>(2*g))&3)<<4))-32;
    }
};
static_assert(sizeof(PairIQ)==2*sizeof(block_iq4_xs));
inline void pack(PairIQ *dst,const block_iq4_xs *src,int rows,int nb) {
    for(int r=0;r<rows;r+=2) for(int i=0;i<nb;++i) {
        auto &p=dst[r/2*nb+i];
        for(int l=0;l<2;++l) {
            auto &b=src[(r+l)*nb+i];
            std::memcpy(p.d+l,&b.d,2);
            p.high[l]=b.scales_h;
            std::memcpy(p.low[l],b.scales_l,4);
            for(int j=0;j<4;++j) for(int a=0;a<16;++a) {
                int x=b.qs[32*j+a], y=b.qs[32*j+16+a];
                p.codes[j][32*l+a]=(x&15)|(y<<4);
                p.codes[j][32*l+16+a]=(x>>4)|(y&240);
            }
        }
    }
}
template<int N> inline void dot(const PairIQ *p,int nb,const block_q8_K *const *ys,float *const *outs,int row) {
    static constexpr int8_t table[]={-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
#if QROX_VNNI
    const auto lut=_mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i*)table));
    __m512 sums[N];
    for(auto &s:sums) s=_mm512_setzero_ps();
    for(int i=0;i<nb;++i) {
        auto &b=p[i];
        __m512i acc[N];
        for(auto &a:acc) a=_mm512_setzero_si512();
        for(int j=0;j<4;++j) {
            const auto codes=_mm512_loadu_si512(b.codes[j]);
            for(int h=0;h<2;++h) {
                int g=2*j+h;
                const auto ix=h ? _mm512_srli_epi16(codes,4) : codes;
                auto q=_mm512_shuffle_epi8(lut,_mm512_and_si512(ix,_mm512_set1_epi8(15)));
                auto sc=_mm512_mask_blend_epi32(0xff00,_mm512_set1_epi32(b.scale(0,g)),_mm512_set1_epi32(b.scale(1,g)));
                for(int t=0;t<N;++t) {
                    auto x=_mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i*)(ys[t][i].qs+32*g)));
                    // VNNI needs unsigned magnitudes. No codebook entry is -128.
                    auto signed_q=_mm512_mask_sub_epi8(q,_mm512_movepi8_mask(x),_mm512_setzero_si512(),q);
                    auto d=_mm512_dpbusd_epi32(_mm512_setzero_si512(),_mm512_abs_epi8(x),signed_q);
                    acc[t]=_mm512_add_epi32(acc[t],_mm512_mullo_epi32(d,sc));
                }
            }
        }
        for(int t=0;t<N;++t) {
            float d=ys[t][i].d;
            auto f=_mm512_mask_blend_ps(0xff00,_mm512_set1_ps(fp32(b.d[0])*d),_mm512_set1_ps(fp32(b.d[1])*d));
            sums[t]=_mm512_fmadd_ps(f,_mm512_cvtepi32_ps(acc[t]),sums[t]);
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
                int g=a/32;
                int c=(p[i].codes[g/2][32*l+a%32]>>(4*(g%2)))&15;
                acc+=table[c]*p[i].scale(l,g)*ys[t][i].qs[a];
            }
            sum+=float(acc)*(fp32(p[i].d[l])*ys[t][i].d);
        }
        outs[t][row+l]=sum;
    }
#endif
}
}
