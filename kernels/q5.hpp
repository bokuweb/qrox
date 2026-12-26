#pragma once
#include <cstdint>
#include <cstring>
#include <cmath>
#include <type_traits>
#if defined(__AVX512VNNI__) && defined(__AVX512BW__) && defined(__AVX512DQ__)
#include <immintrin.h>
#define QROX_VNNI 1
#else
#define QROX_VNNI 0
#endif

namespace qrox {
// q5_K pair, exactly 2 * 176 bytes. Each bit mask directly feeds an AVX512 k register.
struct Pair {
    uint8_t low[4][64];
    uint64_t high[8];
    struct Meta {
        uint16_t d, min;
        uint8_t scales[12];
    } meta[2];
};
static_assert(sizeof(Pair)==352, "same footprint as GGUF");
struct Pair4 {
    uint8_t low[4][64];
    Pair::Meta meta[2];
};
static_assert(sizeof(Pair4)==2*sizeof(block_q4_K));
inline void pack(Pair4 *dst,const block_q4_K *src,int rows,int nb) {
    for(int r=0;r<rows;r+=2) for(int i=0;i<nb;++i) {
        auto &p=dst[(r/2)*nb+i];
        for(int lane=0;lane<2;++lane) {
            const auto &x=src[(r+lane)*nb+i];
            std::memcpy(&p.meta[lane],&x,16);
            for(int j=0;j<4;++j) std::memcpy(p.low[j]+lane*32,x.qs+32*j,32);
        }
    }
}
inline void pack(Pair *dst, const block_q5_K *src, int rows, int nb) {
    for (int r=0;r<rows;r+=2) for (int i=0;i<nb;++i) {
        auto &p=dst[(r/2)*nb+i];
        for (int j=0;j<8;++j) p.high[j]=0;
        for (int lane=0;lane<2;++lane) {
            const auto &x=src[(r+lane)*nb+i];
            std::memcpy(&p.meta[lane],&x,16);
            for (int j=0;j<4;++j) std::memcpy(p.low[j]+32*lane,x.qs+32*j,32);
#if QROX_VNNI
            auto bits=_mm256_loadu_si256((const __m256i*)x.qh);
            for (int j=7;j>=0;--j) {
                p.high[j]|=uint64_t(uint32_t(_mm256_movemask_epi8(bits)))<<(lane*32);
                bits=_mm256_add_epi8(bits,bits);
            }
#else
            for (int b=0;b<32;++b) {
                const uint64_t bit=uint64_t(1)<<(32*lane+b);
                for (int j=0;j<8;++j) if ((x.qh[b]>>j)&1) p.high[j]|=bit;
            }
#endif
        }
    }
}
inline int scale(const uint8_t *s,int g) {
    return g<4 ? s[g]&63 : (s[g+4]&15) | ((s[g-4]>>6)<<4);
}
inline int minimum(const uint8_t *s,int g) {
    return g<4 ? s[g+4]&63 : (s[g+4]>>4) | ((s[g]>>6)<<4);
}
inline float fp32(uint16_t x) {
#if QROX_VNNI && defined(__F16C__)
    return _cvtsh_ss(x);
#else
    return ggml_fp16_to_fp32(x);
#endif
}
inline float correction(const Pair::Meta &m,const block_q8_K &y,float acc) {
    int sum=0;
    for (int g=0;g<8;++g)
        sum+=minimum(m.scales,g)*(y.bsums[2*g]+y.bsums[2*g+1]);
    return acc - (fp32(m.min)*y.d)*float(sum);
}
inline float reduce8(const float *v) {
    return ((v[4]+v[0])+(v[6]+v[2])) + ((v[5]+v[1])+(v[7]+v[3]));
}
// Reference path also exercises packed weights on non-x86 build hosts.
template<class P> inline void reference(const P *p,int nb,const block_q8_K *y,float *out) {
    for (int lane=0;lane<2;++lane) {
        float v[8]={}, bias=0;
        for (int i=0;i<nb;++i) {
            const auto &m=p[i].meta[lane];
            int acc[8]={};
            for (int g=0;g<8;++g) for (int b=0;b<32;++b) {
                int pos=lane*32+b;
                int q=((p[i].low[g/2][pos] >> ((g%2)*4)) & 15);
                if constexpr(std::is_same_v<P,Pair>) q|=((p[i].high[g]>>pos)&1)<<4;
                acc[b/4]+=q*int(y[i].qs[g*32+b])*scale(m.scales,g);
            }
            for (int a=0;a<8;++a) v[a]=std::fma(fp32(m.d)*y[i].d,float(acc[a]),v[a]);
            bias=correction(m,y[i],bias);
        }
        out[lane]=reduce8(v)+bias;
    }
}
#if QROX_VNNI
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
inline __m128i bias_pair(__m512i mins,const block_q8_K &y) {
    auto bsums=_mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i*)y.bsums));
    auto prod=_mm512_madd_epi16(mins,bsums);
    auto a=_mm512_castsi512_si256(prod), b=_mm512_extracti64x4_epi64(prod,1);
    auto pairs=_mm256_hadd_epi32(a,b);
    auto partial=_mm256_hadd_epi32(pairs,pairs);
    return _mm_add_epi32(_mm256_castsi256_si128(partial),_mm256_extracti128_si256(partial,1));
}
template<int N,class P> inline void dot(const P *p,int nb,const block_q8_K *const *ys,float *const *outs,int row) {
    __m512 sums[N];
    float bias[N][2]={};
    for (int t=0;t<N;++t) sums[t]=_mm512_setzero_ps();
    const __m512i mask=_mm512_set1_epi8(15);
    for (int i=0;i<nb;++i) {
        __m512i acc[N];
        for (int t=0;t<N;++t) acc[t]=_mm512_setzero_si512();
        const auto *m=p[i].meta;
        auto decoded=unpack_meta(m);
        auto scales=_mm512_cvtepu8_epi32(_mm256_castsi256_si128(_mm256_permute4x64_epi64(decoded,0xd8)));
        auto mins=_mm512_cvtepu8_epi16(_mm256_unpackhi_epi8(decoded,decoded));
        for (int j=0;j<4;++j) {
            const __m512i lo=_mm512_loadu_si512(p[i].low[j]);
            for (int half=0;half<2;++half) {
                int g=2*j+half;
                auto q=_mm512_and_si512(half?_mm512_srli_epi16(lo,4):lo,mask);
                if constexpr(std::is_same_v<P,Pair>) q=_mm512_mask_add_epi8(q,p[i].high[g],q,_mm512_set1_epi8(16));
                auto index=_mm512_mask_blend_epi32(0xff00,_mm512_set1_epi32(g),_mm512_set1_epi32(g+8));
                const auto sc=_mm512_permutexvar_epi32(index,scales);
                for (int t=0;t<N;++t) {
                    auto x=_mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i*)(ys[t][i].qs+32*g)));
                    auto d=_mm512_dpbusd_epi32(_mm512_setzero_si512(),q,x);
                    // The four products fit in signed int16 (4 * 31 * 128 = 15872).
                    // Every scale has a zero high word, so the sign extension
                    // of d in that word contributes zero to the second product.
                    acc[t]=_mm512_dpwssd_epi32(acc[t],d,sc);
                }
            }
        }
        const float d0=fp32(m[0].d), d1=fp32(m[1].d);
        for (int t=0;t<N;++t) {
            const auto &y=ys[t][i];
            auto factor=_mm512_mask_blend_ps(0xff00,_mm512_set1_ps(d0*y.d),_mm512_set1_ps(d1*y.d));
            sums[t]=_mm512_fmadd_ps(factor,_mm512_cvtepi32_ps(acc[t]),sums[t]);
            auto corr=bias_pair(mins,y);
            bias[t][0]-=(fp32(m[0].min)*y.d)*float(_mm_cvtsi128_si32(corr));
            bias[t][1]-=(fp32(m[1].min)*y.d)*float(_mm_extract_epi32(corr,1));
        }
    }
    for (int t=0;t<N;++t) {
        alignas(64) float v[16];
        _mm512_store_ps(v,sums[t]);
        for (int l=0;l<2;++l) outs[t][row+l]=reduce8(v+8*l)+bias[t][l];
    }
}
#else
template<int N,class P> inline void dot(const P *p,int nb,const block_q8_K *const *ys,float *const *outs,int row) {
    for (int t=0;t<N;++t) reference(p,nb,ys[t],outs[t]+row);
}
#endif
} // namespace qrox

#include "native5.hpp"
