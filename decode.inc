// Included in both ordinary and interleaved ggml MUL_MAT_ID paths.
// QROX_DOT computes [start,end) from one selected matrix and Q8_K vector.
if (ith==0 && ne00==512 && ne01==2048 && ne02==256 &&
    ids->type==GGML_TYPE_I32 && ids->ne[0]==8 && ids->ne[1]==ne12)
    qrox_routes(ids->data,ids->nb[0],ids->nb[1],ne12,src0->name);
#if defined(QROX_DECODE) || !defined(__cplusplus)
#ifndef __cplusplus
const char * rust_mode = ne12 <= 8 ? getenv("QROX_RUST_EXPERT") : NULL;
const bool rust_all = rust_mode && !strcmp(rust_mode, "1");
const bool rust_pair_all = rust_mode && !strcmp(rust_mode, "56-pair-all");
const bool rust_group = rust_mode && !strcmp(rust_mode, "56-group");
const bool rust_pair_down = rust_group || (rust_mode && !strcmp(rust_mode, "56-pair-down"));
const bool rust_pair_fold = rust_pair_down ? ne00 == 512 : rust_mode && !strcmp(rust_mode, "56-pair-fold");
const bool rust_pair = rust_pair_down || rust_pair_fold || rust_pair_all || (rust_mode && !strcmp(rust_mode, "56-pair"));
const bool rust_panel = rust_pair || (rust_mode && !strcmp(rust_mode, "56-panel"));
const bool rust_56 = rust_panel || (rust_mode && !strcmp(rust_mode, "56"));
const bool rust_dots = rust_all || rust_56 || (rust_mode && !strcmp(rust_mode, "6"));
#endif
if (
#ifndef QROX_DECODE
    (rust_dots || (rust_mode && !strcmp(rust_mode, "plan"))) &&
#endif
    ne02 == 256 && ne03 == 1 && ne13 == 1 && ne10 == ne00 &&
    ((ne00 == 2048 && (ne01 == 512 || ne01 == 1024)) ||
     (ne00 == 512 && ne01 == 2048)) &&
    (ne11 == 1 || ne11 == 8) && ne12 >= 1 && ne12 <= 8 &&
    ids->ne[0] == 8 && ids->ne[1] == ne12 && ids->type == GGML_TYPE_I32 &&
    src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
    !dst->src[3] && nth > 0 && nth <= 256 && QROX_SUPPORTED) {
    struct qrox_span spans[64];
    uint32_t count;
#if !defined(__cplusplus) && defined(__AVX512VNNI__) && defined(__AVX512BW__) && defined(__AVX2__)
    uint32_t partners[64];
    const bool pairing = rust_pair && ne12 > 1 && (type == GGML_TYPE_Q6_K || (rust_pair_all && type == GGML_TYPE_Q5_K)) &&
        nb01 == ggml_row_size(type, ne00) && nb0 == sizeof(float) && !params->use_ref;
    if (pairing) {
        extern uint32_t qrox_pair_plan(uint32_t,uint32_t,uint32_t,uint32_t,const int32_t *,struct qrox_span *,uint32_t *);
        extern uint32_t qrox_group_plan(uint32_t,uint32_t,uint32_t,uint32_t,const int32_t *,struct qrox_span *,uint32_t *);
        int32_t routes[64];
        for (int i=0; i<ne12*8; ++i)
            memcpy(routes+i, (const char *) ids->data + (i/8)*ids->nb[1] + (i%8)*ids->nb[0], sizeof(int32_t));
        count = (rust_group ? qrox_group_plan : qrox_pair_plan)(ne01, ne12, ith, nth, routes, spans, partners);
    } else
#endif
    count = qrox_plan(ne01, ne12, ith, nth, spans);
    GGML_ASSERT(ggml_row_size(GGML_TYPE_Q8_K, ne00) <= 4096);
#ifdef __cplusplus
    alignas(64) unsigned char scratch[4096];
#else
    _Alignas(64) unsigned char scratch[4096];
#endif
    // Some ggml quantizers leave block sums untouched on all-zero input.
    // Initialize the entire Q8_K buffer before exposing it to Rust.
#ifndef __cplusplus
    if (rust_dots) memset(scratch, 0, ggml_row_size(GGML_TYPE_Q8_K, ne00));
#endif
    const float * last = NULL;
    for (uint32_t j = 0; j < count; ++j) {
        const struct qrox_span s = spans[j];
        const int t = s.slot / 8, slot = s.slot % 8;
        int32_t id;
        memcpy(&id, (const char *) ids->data + t*ids->nb[1] + slot*ids->nb[0], sizeof(id));
        float * out = (float *) ((char *) dst->data + slot*nb1 + t*nb2);
        if (id == -1) {
            memset(out + s.start, 0, (s.end-s.start)*sizeof(float));
            continue;
        }
        GGML_ASSERT(id >= 0 && id < 256);
        const float * input = (const float *) ((const char *) src1->data + t*nb12 + (slot%ne11)*nb11);
        if (last != input) {
            from_float(input, scratch, ne00);
            last = input;
        }
        const char * weights = (const char *) src0->data + id*nb02;
#if !defined(__cplusplus) && defined(QROX_PREFETCH)
        // Four rows ahead, within this worker's range. Only use on multi-token down projections.
        if (!rust_pair_all && type == GGML_TYPE_Q5_K && ne00 == 512 && ne12 > 1) {
            for (uint32_t r = s.start; r < s.end; ++r) {
                if (r + 4 < s.end) {
                    const char * ahead = weights + (r + 4)*nb01;
                    for (size_t offset = 0; offset < nb01; offset += 64) {
                        __builtin_prefetch(ahead + offset, 0, 1);
                    }
                }
                type_traits_cpu[type].vec_dot(512, out+r, 0, weights+r*nb01, 0, scratch, 0, 1);
            }
            continue;
        }
#endif
#ifndef __cplusplus
        if (rust_dots && (type == GGML_TYPE_Q6_K || ((rust_all || rust_56) && type == GGML_TYPE_Q5_K) || (rust_all && (type == GGML_TYPE_Q4_K || type == GGML_TYPE_IQ4_XS))) &&
                nb01 == ggml_row_size(type, ne00) && nb0 == sizeof(float)) {
#if defined(__AVX512VNNI__) && defined(__AVX512BW__) && defined(__AVX2__)
            if (pairing && partners[j] >= 256) {
                // A nonzero upper byte denotes a third or fourth input.
                const int n = partners[j] >= 65536 ? 4 : 3;
                _Alignas(64) unsigned char extra[3][2368] = {0};
                const void * xs[4] = { scratch };
                float * ys[4] = { out+s.start };
                GGML_ASSERT(ggml_row_size(GGML_TYPE_Q8_K, ne00) <= sizeof(extra[0]));
                for (int a=1; a<n; ++a) {
                    const int index = (partners[j] >> (8*(a-1))) & 255;
                    const int token = index/8, route = index%8;
                    const float * vector = (const float *) ((const char *)src1->data + token*nb12 + (route%ne11)*nb11);
                    from_float(vector, extra[a-1], ne00);
                    xs[a] = extra[a-1];
                    ys[a] = (float *) ((char *)dst->data + route*nb1 + token*nb2) + s.start;
                }
                extern bool qrox_q6_group(const void *,const void *const *,float *const *,size_t,size_t,size_t);
                if (qrox_q6_group(weights+s.start*nb01,xs,ys,s.end-s.start,ne00/256,n)) {
                    static atomic_int seen_group[2];
                    const int down = ne00 == 512;
                    if (!atomic_load_explicit(&seen_group[down], memory_order_relaxed) &&
                        !atomic_exchange_explicit(&seen_group[down], 1, memory_order_relaxed))
                        fprintf(stderr, "QROX_Q6_GROUP active %s\n", down ? "down" : "gate-up");
                    continue;
                }
                for (int a=1; a<n; ++a)
                    for (uint32_t r=s.start; r<s.end; ++r)
                        type_traits_cpu[type].vec_dot(ne00, ys[a]+(r-s.start), 0, weights+r*nb01, 0, xs[a], 0, 1);
            }
            if (pairing && partners[j] < 64) {
                const int t2 = partners[j]/8, slot2 = partners[j]%8;
                const float * input2 = (const float *) ((const char *)src1->data + t2*nb12 + (slot2%ne11)*nb11);
                float * out2 = (float *) ((char *)dst->data + slot2*nb1 + t2*nb2);
                _Alignas(64) unsigned char scratch2[4096];
                memset(scratch2, 0, ggml_row_size(GGML_TYPE_Q8_K, ne00));
                from_float(input2, scratch2, ne00);
                extern bool qrox_q6_pair(const void *,const void *,const void *,float *,float *,size_t,size_t);
                extern bool qrox_q6_pair_fold(const void *,const void *,const void *,float *,float *,size_t,size_t);
                extern bool qrox_q5_pair(const void *,const void *,const void *,float *,float *,size_t,size_t);
                const bool q5 = type == GGML_TYPE_Q5_K;
                if (!(q5 ? qrox_q5_pair : rust_pair_fold ? qrox_q6_pair_fold : qrox_q6_pair)(weights+s.start*nb01, scratch, scratch2, out+s.start, out2+s.start, s.end-s.start, ne00/256)) {
                    // The Rust object may have been built with fewer ISA features.
                    for (uint32_t r=s.start; r<s.end; ++r)
                        type_traits_cpu[type].vec_dot(ne00, out2+r, 0, weights+r*nb01, 0, scratch2, 0, 1);
                } else {
                    static atomic_int seen_pair[3];
                    const int route = q5 ? 1 : rust_pair_fold ? 2 : 0;
                    if (!atomic_load_explicit(&seen_pair[route], memory_order_relaxed) &&
                        !atomic_exchange_explicit(&seen_pair[route], 1, memory_order_relaxed))
                        fprintf(stderr, "%s", q5 ? "QROX_Q5_PAIR active\n" : rust_pair_fold ? "QROX_Q6_PAIR_FOLD active\n" : "QROX_Q6_PAIR active\n");
                    continue;
                }
            }
#endif
            if (rust_panel && type == GGML_TYPE_Q6_K) {
                extern bool qrox_q6_panel(const void *, const void *, float *, size_t, size_t);
                if (qrox_q6_panel(weights + s.start*nb01, scratch, out+s.start, s.end-s.start, ne00/256)) {
                    static atomic_int seen[2];
                    const int down = ne00 == 512;
                    if (!atomic_load_explicit(&seen[down], memory_order_relaxed) &&
                            !atomic_exchange_explicit(&seen[down], 1, memory_order_relaxed))
                        fprintf(stderr, "QROX_Q6_PANEL active %s\n", down ? "down" : "original-gate-up");
                    continue;
                }
            }
            extern bool qrox_rust_expert(const void *, const void *, float *, size_t, size_t, size_t);
            if (qrox_rust_expert(weights + s.start*nb01, scratch, out+s.start,
                                 s.end-s.start, ne00/256, ggml_type_size(type))) {
                static atomic_int announced[GGML_TYPE_COUNT];
                if (ith == 0 && !atomic_load_explicit(&announced[type], memory_order_relaxed) &&
                        !atomic_exchange_explicit(&announced[type], 1, memory_order_relaxed))
                    fprintf(stderr, "QROX_RUST_EXPERT active %s\n", ggml_type_name(type));
                continue;
            }
        }
#endif
        QROX_DOT
    }
    return;
}
#endif
#undef QROX_DOT
#undef QROX_SUPPORTED
