#pragma once
#include "q5.hpp"

namespace qrox {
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
#if QROX_VNNI
// Only for private Q8_K scratch consumed by the packed IQ4_XS path.
// bsums retain their signed convention and are unused by that path.
inline void bias_iq_input(block_q8_K &x) {
    for(int g=0;g<256;g+=64) {
        const auto v=_mm512_loadu_si512(x.qs+g);
        _mm512_storeu_si512(x.qs+g,_mm512_xor_si512(v,_mm512_set1_epi8(-128)));
    }
}
#endif
template<int N, bool Offset=false, bool Prebiased=false, bool Paired=false> inline void dot(const PairIQ *p,int nb,const block_q8_K *const *ys,float *const *outs,int row) {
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
                // (x + 128) * q - 128 * q. Share the correction across
                // inputs and keep all four-byte partial sums in their lanes.
                const auto bias=_mm512_set1_epi8(-128);
                __m512i correction;
                if constexpr(Offset)
                    correction=_mm512_dpbusd_epi32(_mm512_setzero_si512(),bias,_mm512_sub_epi8(_mm512_setzero_si512(),q));
                for(int t=0;t<N;++t) {
                    auto x=_mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i*)(ys[t][i].qs+32*g)));
                    __m512i d;
                    if constexpr(Offset) {
                        if constexpr(!Prebiased) x=_mm512_xor_si512(x,bias);
                        d=_mm512_dpbusd_epi32(correction,x,q);
                    } else {
                        auto signed_q=_mm512_mask_sub_epi8(q,_mm512_movepi8_mask(x),_mm512_setzero_si512(),q);
                        d=_mm512_dpbusd_epi32(_mm512_setzero_si512(),_mm512_abs_epi8(x),signed_q);
                    }
                    acc[t]=_mm512_add_epi32(acc[t],_mm512_mullo_epi32(d,sc));
                }
            }
        }
        __m512 scales;
        if constexpr(Paired) {
            auto both=_mm_cvtph_ps(_mm_loadu_si32(b.d));
            scales=_mm512_permutexvar_ps(_mm512_maskz_set1_epi32(0xff00,1),_mm512_castps128_ps512(both));
        }
        for(int t=0;t<N;++t) {
            float d=ys[t][i].d;
            __m512 f;
            if constexpr(Paired) f=_mm512_mul_ps(scales,_mm512_set1_ps(d));
            else f=_mm512_mask_blend_ps(0xff00,_mm512_set1_ps(fp32(b.d[0])*d),_mm512_set1_ps(fp32(b.d[1])*d));
            sums[t]=_mm512_fmadd_ps(f,_mm512_cvtepi32_ps(acc[t]),sums[t]);
        }
    }
    for(int t=0;t<N;++t) {
        if constexpr(Paired) {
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

namespace qrox {
// Keep GGUF order for tiled prefill. Each pair of 16-byte code vectors
// expands to two adjacent groups of 32 signed codebook values.
template<int N> inline void native_dot(const block_iq4_xs *w,int nb,const block_q8_K *const *ys,float *const *outs,int row) {
#if QROX_VNNI
    const auto lut=_mm512_broadcast_i32x4(_mm_setr_epi8(-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113));
    __m256 sums[N];
    for(auto &v:sums) v=_mm256_setzero_ps();
    for(int i=0;i<nb;++i) {
        const auto &b=w[i];
        __m512i acc[N];
        for(auto &v:acc) v=_mm512_setzero_si512();
        for(int j=0;j<4;++j) {
            auto raw=_mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i*)(b.qs+32*j)));
            auto codes=_mm512_permutex2var_epi64(raw,_mm512_setr_epi64(0,1,8,9,2,3,10,11),_mm512_srli_epi16(raw,4));
            auto q=_mm512_shuffle_epi8(lut,_mm512_and_si512(codes,_mm512_set1_epi8(15)));
            int hi=b.scales_h>>(4*j);
            int a=((b.scales_l[j]&15)|((hi&3)<<4))-32;
            int z=((b.scales_l[j]>>4)|((hi&12)<<2))-32;
            auto sc=_mm512_mask_blend_epi32(0xff00,_mm512_set1_epi32(a),_mm512_set1_epi32(z));
            for(int t=0;t<N;++t) {
                auto x=_mm512_loadu_si512(ys[t][i].qs+64*j);
                auto sq=_mm512_mask_sub_epi8(q,_mm512_movepi8_mask(x),_mm512_setzero_si512(),q);
                auto d=_mm512_dpbusd_epi32(_mm512_setzero_si512(),_mm512_abs_epi8(x),sq);
                acc[t]=_mm512_add_epi32(acc[t],_mm512_mullo_epi32(d,sc));
            }
        }
        uint16_t scale;
        std::memcpy(&scale,&b.d,2);
        for(int t=0;t<N;++t) {
            auto v=_mm256_add_epi32(_mm512_castsi512_si256(acc[t]),_mm512_extracti64x4_epi64(acc[t],1));
            sums[t]=_mm256_fmadd_ps(_mm256_set1_ps(fp32(scale)*ys[t][i].d),_mm256_cvtepi32_ps(v),sums[t]);
        }
    }
    for(int t=0;t<N;++t) {
        alignas(32) float v[8];
        _mm256_store_ps(v,sums[t]);
        outs[t][row]=reduce8(v);
    }
#else
    for(int t=0;t<N;++t)
        ggml_get_type_traits_cpu(GGML_TYPE_IQ4_XS)->vec_dot(nb*256,outs[t]+row,0,w,0,ys[t],0,1);
#endif
}
}
