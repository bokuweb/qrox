#pragma once
// One summary per graph, written after the last barrier by worker zero.
struct qrox_stats {
    int64_t us[GGML_OP_COUNT+3];
    int calls[GGML_OP_COUNT+3];
};
static void qrox_report(const struct qrox_stats *stats) {
    const char *groups[]={"FUSED_SWIGLU","EXPERT_GATE_UP","EXPERT_DOWN"};
    for(int i=0;i<GGML_OP_COUNT+3;++i) if(stats->calls[i]) {
        fprintf(stderr,"QROX_OP %s %d %lld\n",
                i<GGML_OP_COUNT?ggml_op_name((enum ggml_op)i):groups[i-GGML_OP_COUNT],
                stats->calls[i], (long long)stats->us[i]);
    }
}
