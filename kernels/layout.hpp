#pragma once
#include <cstdint>
#include <type_traits>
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
// Two rows share each activation vector. Keep both high bits compressed.
struct Pair6 {
    uint8_t low[4][64], high[2][64];
    int8_t scales[32];
    uint16_t d[2];
};
struct Pair4 {
    uint8_t low[4][64];
    Pair::Meta meta[2];
};
static_assert(sizeof(Pair4)==2*sizeof(block_q4_K));
inline int scale(const uint8_t *s,int g) {
    return g<4 ? s[g]&63 : (s[g+4]&15) | ((s[g-4]>>6)<<4);
}
inline int minimum(const uint8_t *s,int g) {
    return g<4 ? s[g+4]&63 : (s[g+4]>>4) | ((s[g]>>6)<<4);
}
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
}
