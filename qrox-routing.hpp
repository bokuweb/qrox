#pragma once
#include <cstring>
#include <cstdint>

// The Qwen4 router sorts eight weights in descending order before this step.
// Preserve the layer's total scale, including any expert_weights_scale factor.
inline void qrox_trim_weights(float * out, const float * w, int mass_pct) {
    float total = 0, kept = 0;
    for (int j = 0; j < 8; ++j) total += w[j];
    int k = 0;
    while (k < 8 && kept < total*(mass_pct*0.01f)) kept += w[k++];
    if (mass_pct >= 100 || k == 8 || !(kept > 0)) {
        std::memcpy(out, w, 8*sizeof(float));
    } else {
        for (int j = 0; j < 8; ++j) out[j] = j < k ? w[j]*(total/kept) : 0;
    }
}

inline void qrox_mask_ids(int32_t * out, const int32_t * ids, const float * w) {
    for (int j = 0; j < 8; ++j) out[j] = w[j] == 0 ? -1 : ids[j];
}
