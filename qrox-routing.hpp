#pragma once
#include <cstdlib>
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

inline int qrox_history_mass() {
    static const int pct=[] {
        const char * v=std::getenv("QROX_HISTORY_MASS");
        return v && (!std::strcmp(v,"40") || !std::strcmp(v,"50") || !std::strcmp(v,"60")) ? std::atoi(v) : 0;
    }();
    return pct;
}

inline bool qrox_history_trim() {
    static const bool enabled=[] {
        const char * v=std::getenv("QROX_HISTORY_TRIM");
        return v && !std::strcmp(v,"1");
    }();
    return enabled;
}

// Batch-local approximation. Keep the union of the first 'floor' experts,
// then reuse those weights for lower-ranked routes up to rank six.
struct qrox_route_stats { int before=0, after=0, slots=0; };
inline qrox_route_stats qrox_shared_routes(float * out, const float * w, const int32_t * ids,
                                          size_t stride, int tokens, int floor, int width=0,
                                          int mass_pct=qrox_history_mass(), bool trim=qrox_history_trim()) {
    bool seen[256]={}, hot[256]={};
    qrox_route_stats stats;
    for (int t=0;t<tokens;++t) {
        for (int j=0;j<8;++j) {
            const uint32_t id=ids[t*stride+j];
            if (id>=256) {
                std::memcpy(out,w,tokens*8*sizeof(float));
                return {};
            }
            if (!seen[id]) { seen[id]=true; ++stats.before; }
            if (j<floor && !hot[id]) { hot[id]=true; ++stats.after; }
        }
    }
    // split_equal concatenates sequences. Positive width restricts reuse
    // to the current sequence prefix within this microbatch.
    bool history[256]={};
    const bool * active=width ? history : hot;
    for (int t=0;t<tokens;++t,w+=8,out+=8) {
        if (width) {
            if (t%width==0) std::memset(history,0,sizeof(history));
            for (int j=0;j<floor;++j) history[ids[t*stride+j]]=true;
        }
        float sum=0, kept=0;
        for (int j=0;j<8;++j) {
            sum+=w[j];
            out[j]=j<6 && active[ids[t*stride+j]] ? w[j] : 0;
            kept+=out[j];
            stats.slots+=out[j]!=0;
        }
        // If the prefix gives poor coverage, bring in the strongest missing
        // routes until the requested fraction of the router mass is covered.
        // Record them only in this sequence's history. hot is for stats only.
        if (width && mass_pct) {
            for (int j=0;j<8 && kept<sum*(0.01f*mass_pct);++j) {
                if (out[j]!=0 || !(w[j]>0)) continue;
                const int id=ids[t*stride+j];
                out[j]=w[j];
                kept+=w[j];
                history[id]=true;
                if (!hot[id]) { hot[id]=true; ++stats.after; }
                ++stats.slots;
            }
            // Keep the history intact for the next token. Drop only the
            // weakest current contributions that fit within the mass budget.
            if (trim) {
                for (int j=7;j>=floor;--j) {
                    if (!(out[j]>0)) continue;
                    if (kept-out[j]<sum*(0.01f*mass_pct)) break;
                    kept-=out[j];
                    out[j]=0;
                    --stats.slots;
                }
            }
        }
        if (kept>0) {
            for (int j=0;j<8;++j) out[j]*=sum/kept;
        } else std::memcpy(out,w,8*sizeof(float));
    }
    return stats;
}
