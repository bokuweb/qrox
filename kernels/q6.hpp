#pragma once
#include "q5.hpp"

namespace qrox {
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

template<int N,bool Factors,bool Shared=false> inline void dot6(const Pair6 *p,int nb,const block_q8_K *const *ys,float *const *outs,int row) {
#if QROX_VNNI
    __m512 sums[N];
    for(int t=0;t<N;++t) sums[t]=_mm512_setzero_ps();
    // Each 16-element scale serves four consecutive VNNI int32 lanes.
    const auto idx=_mm512_set_epi32(17,17,17,17,16,16,16,16,1,1,1,1,0,0,0,0);
    for(int i=0;i<nb;++i) {
        const auto &b=p[i];
        __m128 header;
        if constexpr(Factors) header=_mm_cvtph_ps(_mm_loadu_si32(b.d));
        const auto scales=_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i*)b.scales));
        __m512i correction;
        __m512 weights;
        if constexpr(Shared) {
            static_assert(Factors);
            // -32 * signed byte is in [-4064,4096], exact in each signed word.
            correction=_mm512_slli_epi16(_mm512_sub_epi16(_mm512_setzero_si512(),scales),5);
            weights=_mm512_permutexvar_ps(_mm512_maskz_set1_epi32(0xff00,1),_mm512_castps128_ps512(header));
        }
        __m512i acc[N];
        for(int t=0;t<N;++t) {
            const auto bs=_mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i*)ys[t][i].bsums));
            // Subtract 32 times the scaled input sum before floating point conversion.
            if constexpr(Shared) acc[t]=_mm512_madd_epi16(correction,bs);
            else acc[t]=_mm512_slli_epi32(_mm512_madd_epi16(_mm512_sub_epi16(_mm512_setzero_si512(),scales),bs),5);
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
            __m512 factor;
            if constexpr(Shared) factor=_mm512_mul_ps(weights,_mm512_set1_ps(d));
            else if constexpr(Factors) {
                const auto scaled=_mm_mul_ps(header,_mm_set1_ps(d));
                factor=_mm512_permutexvar_ps(_mm512_maskz_set1_epi32(0xff00,1),_mm512_castps128_ps512(scaled));
            } else factor=_mm512_mask_blend_ps(0xff00,_mm512_set1_ps(fp32(b.d[0])*d),_mm512_set1_ps(fp32(b.d[1])*d));
            sums[t]=_mm512_fmadd_ps(factor,_mm512_cvtepi32_ps(acc[t]),sums[t]);
        }
    }
    for(int t=0;t<N;++t) {
        if constexpr(Factors) {
            _mm_storel_epi64((__m128i*)(outs[t]+row),_mm_castps_si128(reduce_pair(sums[t])));
            continue;
        }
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

template<int N> inline void dot(const Pair6 *p,int nb,const block_q8_K *const *ys,float *const *outs,int row) {
#if QROX_VNNI
    static const bool factors=[] {
        const auto *v=std::getenv("QROX_Q6_FACTORS");
        return v && !std::strcmp(v,"1");
    }();
    static const bool shared=[] {
        const auto *v=std::getenv("QROX_Q6_SHARED");
        return v && !std::strcmp(v,"1");
    }();
    if(factors && shared && N>1) return dot6<N,true,true>(p,nb,ys,outs,row);
    if(factors) return dot6<N,true>(p,nb,ys,outs,row);
#endif
    dot6<N,false>(p,nb,ys,outs,row);
}
}

namespace qrox {
// Gate/up in GGUF order. Merge adjacent groups, then fold the two halves
// into the eight lanes used by the reference dot before applying d.
template<int N> inline void native_dot(const block_q6_K *w,int nb,const block_q8_K *const *ys,float *const *outs,int row) {
#if QROX_VNNI
    __m256 sums[N];
    for(auto &s:sums) s=_mm256_setzero_ps();
    const auto idx=_mm512_set_epi32(3,3,3,3,2,2,2,2,1,1,1,1,0,0,0,0);
    for(int i=0;i<nb;++i) {
        const auto &b=w[i];
        auto scales=_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)b.scales));
        __m512i acc[N];
        for(auto &v:acc) v=_mm512_setzero_si512();
        for(int h=0;h<2;++h) {
            auto high=_mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i*)(b.qh+32*h)));
            auto low=_mm512_loadu_si512(b.ql+64*h);
            auto aligned=_mm512_mask_srli_epi16(high,0xffff0000,high,2);
            for(int j=0;j<2;++j) {
                int g=2*h+j;
                auto lo=j ? _mm512_srli_epi16(low,4) : low;
                auto hi=j ? aligned : _mm512_slli_epi16(aligned,4);
                auto q=_mm512_or_si512(_mm512_and_si512(lo,_mm512_set1_epi8(15)),
                                       _mm512_and_si512(hi,_mm512_set1_epi8(48)));
                auto sc=_mm512_maskz_permutexvar_epi16(0x55555555,
                    _mm512_add_epi32(idx,_mm512_set1_epi32(4*g)),_mm512_castsi256_si512(scales));
                for(int t=0;t<N;++t) {
                    auto x=_mm512_loadu_si512(ys[t][i].qs+64*g);
                    auto d=_mm512_dpbusd_epi32(_mm512_setzero_si512(),q,x);
                    acc[t]=_mm512_dpwssd_epi32(acc[t],d,sc);
                }
            }
        }
        for(int t=0;t<N;++t) {
            const auto &y=ys[t][i];
            auto bs=_mm256_loadu_si256((const __m256i*)y.bsums);
            auto corr=_mm256_slli_epi32(_mm256_madd_epi16(scales,bs),5);
            auto v=_mm256_add_epi32(_mm512_castsi512_si256(acc[t]),_mm512_extracti64x4_epi64(acc[t],1));
            auto f=_mm256_cvtepi32_ps(_mm256_sub_epi32(v,corr));
            sums[t]=_mm256_fmadd_ps(_mm256_set1_ps(fp32(b.d)*y.d),f,sums[t]);
        }
    }
    for(int t=0;t<N;++t) {
        alignas(32) float v[8];
        _mm256_store_ps(v,sums[t]);
        outs[t][row]=reduce8(v);
    }
#else
    for(int t=0;t<N;++t)
        ggml_get_type_traits_cpu(GGML_TYPE_Q6_K)->vec_dot(nb*256,outs[t]+row,0,w,0,ys[t],0,1);
#endif
}
}
