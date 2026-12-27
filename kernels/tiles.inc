#include "kernels/layout.hpp"
#if defined(__AVX512VNNI__) && defined(__AVX512BW__) && defined(__AVX512DQ__)
#include "kernels/meta.hpp"
#endif

// A pair spans two output rows. The MMID driver advances in units of
// sizeof(PairBlock) along K, and passes the original blocks-per-row stride.
template<class PairBlock, bool paired_min=false>
static void qrox_unpack_pairs(const PairBlock *pairs, int64_t stride, int rows,
                              tiled_tile_src0 *tile, int slabs) {
    static constexpr uint8_t lut[16]={1,24,45,63,79,93,106,118,129,141,153,166,181,197,217,241};
    GGML_ASSERT(rows%2==0 && rows<=TILED_TILE_ROWS);
#if defined(__AVX512VNNI__) && defined(__AVX512BW__) && defined(__AVX512DQ__)
    const auto table=_mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i*)lut));
    for(int r=0;r<rows;r+=2) for(int s=0;s<slabs;++s) {
        const auto &p=pairs[(r/2)*stride+s];
        const int d=s*TILED_MICRO+r, off=(r*slabs+s)*8;
        if constexpr(std::is_same_v<PairBlock,qrox::PairIQ>) {
            for(int l=0;l<2;++l) {
                tile->d[d+l]=ggml_fp16_to_fp32(p.d[l]);
                uint32_t raw;
                std::memcpy(&raw,p.low[l],4);
                auto low=_mm_cvtepu8_epi16(_mm_cvtsi32_si128(raw));
                auto nibbles=_mm_and_si128(_mm_or_si128(low,_mm_slli_epi16(low,4)),_mm_set1_epi8(15));
                auto upper=_mm256_srlv_epi32(_mm256_set1_epi32(p.high[l]),_mm256_setr_epi32(0,2,4,6,8,10,12,14));
                auto scales=_mm256_or_si256(_mm256_cvtepu8_epi32(nibbles),
                        _mm256_slli_epi32(_mm256_and_si256(upper,_mm256_set1_epi32(3)),4));
                _mm256_storeu_si256((__m256i*)(tile->scales+off+l*slabs*8),_mm256_sub_epi32(scales,_mm256_set1_epi32(32)));
            }
        } else {
            auto meta=qrox::unpack_meta(p.meta);
            for(int l=0;l<2;++l) {
                tile->d[d+l]=ggml_fp16_to_fp32(p.meta[l].d);
                tile->dmin[d+l]=ggml_fp16_to_fp32(p.meta[l].min);
                auto m=l?_mm256_extracti128_si256(meta,1):_mm256_castsi256_si128(meta);
                int idx=off+l*slabs*8;
                _mm256_storeu_si256((__m256i*)(tile->scales+idx),_mm256_cvtepu8_epi32(m));
                if constexpr (paired_min)
                    _mm_storeu_si128((__m128i*)(tile->mins+idx),_mm_cvtepu8_epi16(_mm_srli_si128(m,8)));
                else
                    _mm256_storeu_si256((__m256i*)(tile->mins+idx),_mm256_cvtepu8_epi32(_mm_srli_si128(m,8)));
            }
        }
        for(int j=0;j<4;++j) {
            __m512i raw;
            if constexpr(std::is_same_v<PairBlock,qrox::PairIQ>) raw=_mm512_loadu_si512(p.codes[j]);
            else raw=_mm512_loadu_si512(p.low[j]);
            auto lo=_mm512_and_si512(raw,_mm512_set1_epi8(15));
            auto hi=_mm512_and_si512(_mm512_srli_epi16(raw,4),_mm512_set1_epi8(15));
            if constexpr(std::is_same_v<PairBlock,qrox::PairIQ>) {
                lo=_mm512_shuffle_epi8(table,lo);
                hi=_mm512_shuffle_epi8(table,hi);
            } else if constexpr(std::is_same_v<PairBlock,qrox::Pair>) {
                // Each bit plane covers the same 32 bytes of both rows.
                lo=_mm512_mask_add_epi8(lo,p.high[2*j],lo,_mm512_set1_epi8(16));
                hi=_mm512_mask_add_epi8(hi,p.high[2*j+1],hi,_mm512_set1_epi8(16));
            }
            uint8_t *q=tile->q+off*32+64*j;
            _mm512_storeu_si512(q,_mm512_shuffle_i64x2(lo,hi,0x44));
            _mm512_storeu_si512(q+slabs*256,_mm512_shuffle_i64x2(lo,hi,0xee));
        }
    }
#else
    for(int s=0;s<slabs;++s) for(int r=0;r<rows;++r) {
        const auto &p=pairs[(r/2)*stride+s];
        const int lane=r%2, d=s*TILED_MICRO+r, off=(r*slabs+s)*8;
        uint8_t *q=tile->q+off*32;
        if constexpr(std::is_same_v<PairBlock,qrox::PairIQ>) {
            tile->d[d]=ggml_fp16_to_fp32(p.d[lane]);
            for(int g=0;g<8;++g) tile->scales[off+g]=p.scale(lane,g);
            for(int j=0;j<4;++j) {
                uint8_t low[32], high[32];
                tiled_unpk_nib4(p.codes[j]+lane*32,low,high);
                for(int h=0;h<32;h+=16) {
                    tiled_lut8(lut,low+h,q+64*j+h);
                    tiled_lut8(lut,high+h,q+64*j+32+h);
                }
            }
        } else {
            const auto &m=p.meta[lane];
            tile->d[d]=ggml_fp16_to_fp32(m.d);
            tile->dmin[d]=ggml_fp16_to_fp32(m.min);
            for(int g=0;g<8;++g) {
                tile->scales[off+g]=qrox::scale(m.scales,g);
                tile->mins[off+g]=qrox::minimum(m.scales,g);
            }
            for(int j=0;j<4;++j) tiled_unpk_nib4(p.low[j]+lane*32,q+64*j,q+64*j+32);
            if constexpr(std::is_same_v<PairBlock,qrox::Pair>)
                for(int g=0;g<8;++g) for(int i=0;i<32;++i)
                    q[32*g+i]|=((p.high[g]>>(lane*32+i))&1)*16;
        }
    }
#endif
}
static void tiled_unpack_src0(const qrox::PairIQ *p,int64_t stride,int rows,tiled_tile_src0 *tile,int slabs) {
    qrox_unpack_pairs(p,stride,rows,tile,slabs);
}
static void tiled_unpack_src0(const qrox::Pair4 *p,int64_t stride,int rows,tiled_tile_src0 *tile,int slabs) {
    qrox_unpack_pairs(p,stride,rows,tile,slabs);
}

static void tiled_unpack_src0(const qrox::Pair *p,int64_t stride,int rows,tiled_tile_src0 *tile,int slabs) {
    qrox_unpack_pairs(p,stride,rows,tile,slabs);
}

// Deinterleave only the active tile. The VNNI microkernel consumes unsigned
// 6-bit codes and corrects their bias of 32 using the Q8_K activation sums.
static void tiled_unpack_src0(const qrox::Pair6 *pairs, int64_t stride, int rows,
                              tiled_tile_src0 *tile, int slabs) {
    GGML_ASSERT(rows%2==0 && rows<=TILED_TILE_ROWS);
#if defined(__AVX512BW__) && defined(__AVX512VNNI__)
    static const bool paired=[] {
        const char *v=getenv("QROX_TILE_PAIR6");
        return v && !strcmp(v,"1");
    }();
    if(paired) {
        const auto nibble=_mm512_set1_epi8(15), upper=_mm512_set1_epi8(48);
        for(int r=0;r<rows;r+=2) for(int s=0;s<slabs;++s) {
            const auto &p=pairs[(r/2)*stride+s];
            for(int l=0;l<2;++l) {
                tile->d[s*TILED_MICRO+r+l]=ggml_fp16_to_fp32(p.d[l]);
                _mm512_storeu_si512(tile->scales+16*((r+l)*slabs+s),
                        _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(p.scales+16*l))));
            }
            // Both rows share the same bit positions. Decode before splitting
            // the two 256-bit halves into their respective weight rows.
            for(int h=0;h<2;++h) {
                auto a=_mm512_loadu_si512(p.low[2*h]);
                auto b=_mm512_loadu_si512(p.low[2*h+1]);
                auto hi=_mm512_loadu_si512(p.high[h]);
                auto combine=[&](__m512i low,__m512i high) {
                    return _mm512_or_si512(_mm512_and_si512(low,nibble),_mm512_and_si512(high,upper));
                };
                auto x=combine(a,_mm512_slli_epi16(hi,4));
                auto y=combine(b,_mm512_slli_epi16(hi,2));
                auto z=combine(_mm512_srli_epi16(a,4),hi);
                auto t=combine(_mm512_srli_epi16(b,4),_mm512_srli_epi16(hi,2));
                auto *dst=tile->q+256*(r*slabs+s)+128*h;
                _mm512_storeu_si512(dst,_mm512_shuffle_i64x2(x,y,0x44));
                _mm512_storeu_si512(dst+64,_mm512_shuffle_i64x2(z,t,0x44));
                _mm512_storeu_si512(dst+256*slabs,_mm512_shuffle_i64x2(x,y,0xee));
                _mm512_storeu_si512(dst+256*slabs+64,_mm512_shuffle_i64x2(z,t,0xee));
            }
        }
        return;
    }
#endif
    for(int r=0;r<rows;++r) for(int s=0;s<slabs;++s) {
        const auto &p=pairs[(r/2)*stride+s];
        const int lane=r%2, off=r*slabs+s;
        tile->d[s*TILED_MICRO+r]=ggml_fp16_to_fp32(p.d[lane]);
        const int8_t *scale=p.scales+16*lane;
#if defined(__AVX512BW__)
        _mm512_storeu_si512(tile->scales+16*off,_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)scale)));
#else
        for(int i=0;i<16;++i) tile->scales[16*off+i]=scale[i];
#endif
        for(int half=0;half<2;++half) {
            uint8_t *out=tile->q+256*off+128*half;
            const uint8_t *high=p.high[half]+32*lane;
            tiled_unpk_nib4(p.low[2*half]+32*lane,out,out+64);
            tiled_unpk_nib4(p.low[2*half+1]+32*lane,out+32,out+96);
            tiled_unpk_or<0,4,3>(out,high);
            tiled_unpk_or<2,4,3>(out+32,high);
            tiled_unpk_or<4,4,3>(out+64,high);
            tiled_unpk_or<6,4,3>(out+96,high);
        }
    }
}

#if defined(__AVX512VNNI__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__AVX512DQ__)
void qrox_min_tile(const tiled_tile_src0 & a, const tiled_tile_src1 & b, int i, int j, float * buf);

// Each sum covers 32 signed bytes and fits in i16. Compact forward in place
// once per band, before reusing these four vectors for every weight row.
static void qrox_pair_bsums(tiled_tile_src1 *tile, int j) {
    for (int s=0; s<4; ++s) {
        const int32_t *b=tile->bsums+4*s*TILED_TILE_ROWS+j;
        auto pair=[b](int z) {
            return _mm512_add_epi32(_mm512_load_si512(b+z*TILED_TILE_ROWS),
                                    _mm512_load_si512(b+(z+1)*TILED_TILE_ROWS));
        };
        const auto packed=_mm512_or_si512(_mm512_and_si512(pair(0),_mm512_set1_epi32(0xffff)),
                                           _mm512_slli_epi32(pair(2),16));
        _mm512_store_si512(tile->bsums+s*TILED_TILE_ROWS+j,packed);
    }
}
#endif
