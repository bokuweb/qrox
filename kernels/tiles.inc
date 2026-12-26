#include "kernels/layout.hpp"

// A pair spans two output rows. The MMID driver advances in units of
// sizeof(PairBlock) along K, and passes the original blocks-per-row stride.
template<class PairBlock>
static void qrox_unpack_pairs(const PairBlock *pairs, int64_t stride, int rows,
                              tiled_tile_src0 *tile, int slabs) {
    static constexpr uint8_t lut[16]={1,24,45,63,79,93,106,118,129,141,153,166,181,197,217,241};
    GGML_ASSERT(rows%2==0 && rows<=TILED_TILE_ROWS);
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
        }
    }
}
static void tiled_unpack_src0(const qrox::PairIQ *p,int64_t stride,int rows,tiled_tile_src0 *tile,int slabs) {
    qrox_unpack_pairs(p,stride,rows,tile,slabs);
}
static void tiled_unpack_src0(const qrox::Pair4 *p,int64_t stride,int rows,tiled_tile_src0 *tile,int slabs) {
    qrox_unpack_pairs(p,stride,rows,tile,slabs);
}
