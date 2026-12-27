#pragma once
#include <cstdint>
#include <cstring>
#include <cmath>
#include <cstdlib>
#include <type_traits>
#if defined(__AVX512VNNI__) && defined(__AVX512BW__) && defined(__AVX512DQ__)
#include <immintrin.h>
#define QROX_VNNI 1
#else
#define QROX_VNNI 0
#endif

#include "layout.hpp"
#if QROX_VNNI
#include "meta.hpp"
#endif
namespace qrox {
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
inline __m128 reduce_pair(__m512 v) {
    // Match reduce8 exactly: add lanes four apart, then two, then one.
    v=_mm512_add_ps(_mm512_shuffle_f32x4(v,v,0xb1),v);
    auto a=_mm512_castps512_ps128(v), b=_mm512_extractf32x4_ps(v,2);
    auto pair=_mm_add_ps(_mm_shuffle_ps(a,b,0x44),_mm_shuffle_ps(a,b,0xee));
    auto even=_mm_shuffle_ps(pair,pair,0x88), odd=_mm_shuffle_ps(pair,pair,0xdd);
    return _mm_add_ps(even,odd);
}
inline __m128i bias_pair(__m512i mins,const block_q8_K &y) {
    auto bsums=_mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i*)y.bsums));
    auto prod=_mm512_madd_epi16(mins,bsums);
    auto a=_mm512_castsi512_si256(prod), b=_mm512_extracti64x4_epi64(prod,1);
    auto pairs=_mm256_hadd_epi32(a,b);
    auto partial=_mm256_hadd_epi32(pairs,pairs);
    return _mm_add_epi32(_mm256_castsi256_si128(partial),_mm256_extracti128_si256(partial,1));
}
// Q4_K and Q5_K share one minimum across two adjacent 16-value sums.
// A group of 32 int8 values fits in int16, even at -128.
inline __m128i fold_sums(const block_q8_K &y) {
    const auto *b=(const __m128i*)y.bsums;
    return _mm_hadd_epi16(_mm_loadu_si128(b),_mm_loadu_si128(b+1));
}
inline __m128i folded_bias(__m256i mins,__m128i sums) {
    auto prod=_mm256_madd_epi16(mins,_mm256_broadcastsi128_si256(sums));
    auto a=_mm256_castsi256_si128(prod), b=_mm256_extracti128_si256(prod,1);
    auto pairs=_mm_add_epi32(_mm_unpacklo_epi32(a,b),_mm_unpackhi_epi32(a,b));
    return _mm_add_epi32(pairs,_mm_srli_si128(pairs,8));
}
// Four inputs x two weight rows. Each lane holds one pair of adjacent
// activation sums, duplicated for the two rows, before the row loop.
struct Group4 {
    __m256i sums[4];
    __m256 d;
};
template<int N,bool VectorBias,bool Factors=false,bool Fold=false,bool Join=false,bool Group=false,bool Align=false,class P> inline void dot_pair(
        const P *p,int nb,const block_q8_K *const *ys,float *const *outs,int row,const __m128i *folded=nullptr,const Group4 *groups=nullptr) {
    constexpr int panels=(N+3)/4;
    __m256 corrections[panels]={};
    __m512 sums[N];
    float bias[N][2]={};
    __m128 paired[N]={};
    for (int t=0;t<N;++t) sums[t]=_mm512_setzero_ps();
    const __m512i mask=_mm512_set1_epi8(15);
    for (int i=0;i<nb;++i) {
        __m512i acc[N];
        for (int t=0;t<N;++t) acc[t]=_mm512_setzero_si512();
        const auto *m=p[i].meta;
        auto decoded=unpack_meta(m);
        auto bytes=_mm256_castsi256_si128(_mm256_permute4x64_epi64(decoded,0xd8));
        __m512i scales;
        if constexpr(Join) scales=_mm512_castsi256_si512(_mm256_cvtepu8_epi16(bytes));
        else scales=_mm512_cvtepu8_epi32(bytes);
        __m256i compact;
        __m512i mins;
        if constexpr(Fold)
            compact=_mm256_cvtepu8_epi16(_mm256_castsi256_si128(_mm256_permute4x64_epi64(decoded,0xdd)));
        else mins=_mm512_cvtepu8_epi16(_mm256_unpackhi_epi8(decoded,decoded));
        for (int j=0;j<4;++j) {
            const __m512i lo=_mm512_loadu_si512(p[i].low[j]);
            __m512i first[N];
            for (int half=0;half<2;++half) {
                int g=2*j+half;
                auto q=_mm512_and_si512(half?_mm512_srli_epi16(lo,4):lo,mask);
                if constexpr(std::is_same_v<P,Pair>) q=_mm512_mask_add_epi8(q,p[i].high[g],q,_mm512_set1_epi8(16));
                auto index=_mm512_mask_blend_epi32(0xff00,_mm512_set1_epi32(g),_mm512_set1_epi32(g+8));
                if constexpr(Join) index=_mm512_mask_blend_epi32(0xff00,_mm512_set1_epi32(j),_mm512_set1_epi32(j+4));
                const auto sc=_mm512_permutexvar_epi32(index,scales);
                for (int t=0;t<N;++t) {
                    auto x=_mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i*)(ys[t][i].qs+32*g)));
                    auto d=_mm512_dpbusd_epi32(_mm512_setzero_si512(),q,x);
                    // The four products fit in signed int16 (4 * 31 * 128 = 15872).
                    // Every scale has a zero high word, so the sign extension
                    // of d in that word contributes zero to the second product.
                    if constexpr(Join) {
                        // Zip the low signed words of adjacent groups, preserving
                        // all eight partial sums per row and the FP reduction.
                        if(!half) { first[t]=d; continue; }
                        const auto zip=_mm512_set_epi32(
                            0x003e001e,0x003c001c,0x003a001a,0x00380018,
                            0x00360016,0x00340014,0x00320012,0x00300010,
                            0x002e000e,0x002c000c,0x002a000a,0x00280008,
                            0x00260006,0x00240004,0x00220002,0x00200000);
                        // Each high word takes the preceding low word of d.
                        // The low words from first stay in place, so no byte
                        // needs to cross a 128-bit lane boundary.
                        if constexpr(Align)
                            d=_mm512_mask_alignr_epi8(first[t],0xccccccccccccccccULL,d,d,14);
                        else d=_mm512_permutex2var_epi16(first[t],zip,d);
                    }
                    acc[t]=_mm512_dpwssd_epi32(acc[t],d,sc);
                }
            }
        }
        const float d0=fp32(m[0].d), d1=fp32(m[1].d);
        __m128 min_pair, header;
        if constexpr(VectorBias) {
            // Both GGUF row headers start with adjacent fp16 d and dmin.
            const auto headers=_mm_unpacklo_epi32(_mm_loadu_si32(m),_mm_loadu_si32(m+1));
            const auto f=header=_mm_cvtph_ps(headers);
            min_pair=_mm_shuffle_ps(f,f,_MM_SHUFFLE(3,1,3,1));
        }
        if constexpr(Group) {
            static_assert(N>=4 && Join && Fold && Factors);
            // compact contains four pairs of minima per row.
            auto a=_mm256_castsi256_si128(compact), b=_mm256_extracti128_si256(compact,1);
            auto lo=_mm_unpacklo_epi32(a,b), hi=_mm_unpackhi_epi32(a,b);
            for(int h=0;h<panels;++h) {
                const auto &g=groups[i*panels+h];
                auto corr=_mm256_madd_epi16(_mm256_broadcastq_epi64(lo),g.sums[0]);
                corr=_mm256_add_epi32(corr,_mm256_madd_epi16(_mm256_broadcastq_epi64(_mm_srli_si128(lo,8)),g.sums[1]));
                corr=_mm256_add_epi32(corr,_mm256_madd_epi16(_mm256_broadcastq_epi64(hi),g.sums[2]));
                corr=_mm256_add_epi32(corr,_mm256_madd_epi16(_mm256_broadcastq_epi64(_mm_srli_si128(hi,8)),g.sums[3]));
                const auto dm4=_mm256_mul_ps(_mm256_broadcast_ps(&min_pair),g.d);
                corrections[h]=_mm256_fnmadd_ps(dm4,_mm256_cvtepi32_ps(corr),corrections[h]);
            }
        }
        for (int t=0;t<N;++t) {
            const auto &y=ys[t][i];
            __m512 factor;
            __m128 dm;
            if constexpr(Factors) {
                static_assert(VectorBias);
                // [d0, min0, d1, min1] times the shared activation scale.
                const auto scaled=_mm_mul_ps(header,_mm_set1_ps(y.d));
                dm=_mm_shuffle_ps(scaled,scaled,_MM_SHUFFLE(3,1,3,1));
                const auto indices=_mm512_maskz_set1_epi32(0xff00,2);
                factor=_mm512_permutexvar_ps(indices,_mm512_castps128_ps512(scaled));
            } else {
                factor=_mm512_mask_blend_ps(0xff00,_mm512_set1_ps(d0*y.d),_mm512_set1_ps(d1*y.d));
                if constexpr(VectorBias) dm=_mm_mul_ps(min_pair,_mm_set1_ps(y.d));
            }
            sums[t]=_mm512_fmadd_ps(factor,_mm512_cvtepi32_ps(acc[t]),sums[t]);
            if constexpr(Group) continue;
            __m128i corr;
            if constexpr(Fold) corr=folded_bias(compact,folded[i*N+t]);
            else corr=bias_pair(mins,y);
            if constexpr(VectorBias) {
                paired[t]=_mm_fnmadd_ps(dm,_mm_cvtepi32_ps(corr),paired[t]);
            } else {
                bias[t][0]-=(fp32(m[0].min)*y.d)*float(_mm_cvtsi128_si32(corr));
                bias[t][1]-=(fp32(m[1].min)*y.d)*float(_mm_extract_epi32(corr,1));
            }
        }
    }
    if constexpr(Group) {
        for(int h=0;h<panels;++h) {
            const auto lo=_mm256_castps256_ps128(corrections[h]);
            const auto hi=_mm256_extractf128_ps(corrections[h],1);
            paired[4*h]=lo;
            if(4*h+1<N) paired[4*h+1]=_mm_movehl_ps(lo,lo);
            if(4*h+2<N) paired[4*h+2]=hi;
            if(4*h+3<N) paired[4*h+3]=_mm_movehl_ps(hi,hi);
        }
    }
    for (int t=0;t<N;++t) {
        if constexpr(Factors) {
            _mm_storel_epi64((__m128i*)(outs[t]+row),_mm_castps_si128(_mm_add_ps(reduce_pair(sums[t]),paired[t])));
            continue;
        }
        alignas(64) float v[16];
        _mm512_store_ps(v,sums[t]);
        if constexpr(VectorBias) _mm_storel_epi64((__m128i*)bias[t],_mm_castps_si128(paired[t]));
        for (int l=0;l<2;++l) outs[t][row+l]=reduce8(v+8*l)+bias[t][l];
    }
}

inline bool fold_enabled() {
    static const bool enabled=[] {
        const char *v=std::getenv("QROX_FOLD_SUMS");
        return v && !std::strcmp(v,"1");
    }();
    return enabled;
}
template<int N,class P> inline void folded_rows(const P *p,int nb,const block_q8_K *const *ys,
                                               float *const *outs,int lo,int hi,bool short_batch) {
    GGML_ASSERT(nb<=8);
    __m128i folded[8*N];
    for(int i=0;i<nb;++i) for(int t=0;t<N;++t) folded[i*N+t]=fold_sums(ys[t][i]);
    static const bool join=[] {
        const auto *v=std::getenv("QROX_JOIN_SCALES");
        return v && !std::strcmp(v,"1");
    }();
    auto joined=[&](auto flag) {
        constexpr bool align=decltype(flag)::value;
        if constexpr(N>=4) {
            static const bool grouped=[] {
                const auto *v=std::getenv("QROX_GROUP_BIAS");
                return v && !std::strcmp(v,"1");
            }();
            if(grouped && !short_batch) {
                constexpr int panels=(N+3)/4;
                Group4 groups[8*panels];
                for(int i=0;i<nb;++i) for(int h=0;h<panels;++h) {
                    auto &g=groups[i*panels+h];
                    // Duplicate the last valid input in unused lanes of a tail.
                    const auto index=[&](int t){return 4*h+t<N ? 4*h+t : N-1;};
                    for(int j=0;j<4;++j) {
                        alignas(32) int32_t lane[8];
                        for(int t=0;t<4;++t) {
                            std::memcpy(&lane[2*t],(const char*)&folded[N*i+index(t)]+4*j,4);
                            lane[2*t+1]=lane[2*t];
                        }
                        g.sums[j]=_mm256_load_si256((const __m256i*)lane);
                    }
                    const auto d=[&](int t){return ys[index(t)][i].d;};
                    g.d=_mm256_setr_ps(d(0),d(0),d(1),d(1),d(2),d(2),d(3),d(3));
                }
                for(int r=lo;r<hi;r+=2,p+=nb) dot_pair<N,true,true,true,true,true,align>(p,nb,ys,outs,r,nullptr,groups);
                return;
            }
        }
        static const bool ahead=[] {
            const auto *v=std::getenv("QROX_PAIR_LOOK");
            return v && !std::strcmp(v,"1");
        }();
        if(ahead && short_batch && nb==2 && std::is_same_v<P,Pair>) {
            // Touch alternate cache lines of the next pair, bounded by this strip.
            for(int r=lo;r<hi;r+=2,p+=nb) {
                if(r+2<hi) {
                    for(int b=0;b<nb;++b) {
                        const char *next=reinterpret_cast<const char *>(p+nb+b);
                        for(size_t offset=0;offset<sizeof(P);offset+=128)
                            _mm_prefetch(next+offset,_MM_HINT_T0);
                    }
                }
                dot_pair<N,true,true,true,true,false,align>(p,nb,ys,outs,r,folded);
            }
            return;
        }
        for(int r=lo;r<hi;r+=2,p+=nb) dot_pair<N,true,true,true,true,false,align>(p,nb,ys,outs,r,folded);
        return;
    };
    if(join) {
        static const bool use_align=[] {
            const auto *v=std::getenv("QROX_ALIGN_WORDS");
            return v && !std::strcmp(v,"1");
        }();
        // Only Q5_K down projections benefited across both prompt sizes.
        if constexpr(std::is_same_v<P,Pair>) {
            if(use_align && nb==2) return joined(std::true_type{});
        }
        return joined(std::false_type{});
    }
    for(int r=lo;r<hi;r+=2,p+=nb) dot_pair<N,true,true,true>(p,nb,ys,outs,r,folded);
}
inline bool vector_bias() {
    static const bool enabled=[] {
        const auto *s=std::getenv("QROX_VECTOR_BIAS");
        return s && std::strcmp(s,"1")==0;
    }();
    return enabled;
}
template<int N,class P> inline void dot(const P *p,int nb,const block_q8_K *const *ys,float *const *outs,int row) {
    static const bool factors=[] {
        const auto *v=std::getenv("QROX_PAIR_FACTORS");
        return v && !std::strcmp(v,"1");
    }();
    if(factors) dot_pair<N,true,true>(p,nb,ys,outs,row);
    else if(vector_bias()) dot_pair<N,true>(p,nb,ys,outs,row);
    else dot_pair<N,false>(p,nb,ys,outs,row);
}
#else
template<int N,class P> inline void dot(const P *p,int nb,const block_q8_K *const *ys,float *const *outs,int row) {
    for (int t=0;t<N;++t) reference(p,nb,ys[t],outs[t]+row);
}
#endif
} // namespace qrox

#include "native5.hpp"
