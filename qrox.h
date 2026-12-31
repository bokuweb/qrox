#include <stdint.h>
struct qrox_span { uint32_t slot, start, end; };
#ifdef __cplusplus
extern "C"
#endif
uint32_t qrox_plan(uint32_t, uint32_t, uint32_t, uint32_t, struct qrox_span *);

// Count passes over each down matrix without logging token or expert IDs.
// This is a logical work estimate, independent of cache and prefetch effects.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static inline void qrox_routes(const void *ids, size_t stride, size_t pitch, int tokens, const char *weight) {
    const char *enabled = getenv("QROX_ROUTES");
    if (enabled && ((!strcmp(enabled,"mtp5") && tokens==5) ||
                    (!strcmp(enabled,"capture") && tokens==512) ||
                    (!strcmp(enabled,"six") && tokens==6) ||
                    (!strcmp(enabled,"eight") && tokens==8) ||
                    (!strcmp(enabled,"decode") && tokens==1))) {
        // Explicit synthetic fixture recording only. One byte per selected expert.
        static const char hex[]="0123456789abcdef";
        char line[8193];
        for(int t=0;t<tokens;++t) for(int s=0;s<8;++s) {
            int32_t id;
            memcpy(&id,(const char *)ids+t*pitch+s*stride,sizeof(id));
            if(id<0 || id>=256) return;
            int j=2*(8*t+s);
            line[j]=hex[id>>4];
            line[j+1]=hex[id&15];
        }
        line[16*tokens]=0;
        fprintf(stderr,"%s %s\n",tokens==5 ? "QROX_FIVE" : tokens==1 ? "QROX_STEP" : tokens==6 ? "QROX_SIX" : tokens==8 ? "QROX_EIGHT" : "QROX_CAPTURE",line);
        return;
    }
    if (!enabled) return;
    if (tokens<=8) {
        if (strcmp(enabled,"verify")) return;
        int layer;
        if (sscanf(weight,"blk.%d.",&layer)!=1 || layer<0 || layer>=40) return;
        // Record only the cardinality, including candidates the verifier will reject.
        unsigned char seen[256] = {0};
        int active=0;
        for (int t=0;t<tokens;++t) for (int s=0;s<8;++s) {
            int32_t id;
            memcpy(&id,(const char *)ids+t*pitch+s*stride,sizeof(id));
            if (id<0 || id>=256) return;
            active+=!seen[id];
            seen[id]=1;
        }
        fprintf(stderr,"QROX_VERIFY_ROUTE %d %d %d\n",layer,tokens,active);
        return;
    }
    if (strcmp(enabled,"1")) return;
    int hits[256] = {0};
    for (int t=0;t<tokens;++t) for (int s=0;s<8;++s) {
        int32_t id;
        memcpy(&id,(const char *)ids+t*pitch+s*stride,sizeof(id));
        if (id>=0 && id<256) ++hits[id];
    }
    int active=0, four=0, six=0, eight=0, tiled=0, routed=0, tiled24=0, routed24=0;
    for (int i=0;i<256;++i) {
        active+=hits[i]>0;
        if (hits[i]>=12) {
            ++tiled;
            routed+=hits[i];
        }
        if (hits[i]>=24) {
            ++tiled24;
            routed24+=hits[i];
        }
        four+=(hits[i]+3)/4;
        six+=(hits[i]+5)/6;
        eight+=(hits[i]+7)/8;
    }
    fprintf(stderr,"QROX_ROUTES tokens=%d active=%d w4=%d w6=%d w8=%d tiled=%d routed=%d tiled24=%d routed24=%d\n",
            tokens,active,four,six,eight,tiled,routed,tiled24,routed24);
}
