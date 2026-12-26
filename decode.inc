// Included in both ordinary and interleaved ggml MUL_MAT_ID paths.
// QROX_DOT computes [start,end) from one selected matrix and Q8_K vector.
if (ith==0 && ne00==512 && ne01==2048 && ne02==256 && (ne12>8 || ne12==1) &&
    ids->type==GGML_TYPE_I32 && ids->ne[0]==8 && ids->ne[1]==ne12)
    qrox_routes(ids->data,ids->nb[0],ids->nb[1],ne12);
#ifdef QROX_DECODE
if (ne02 == 256 && ne03 == 1 && ne13 == 1 && ne10 == ne00 &&
    ((ne00 == 2048 && (ne01 == 512 || ne01 == 1024)) ||
     (ne00 == 512 && ne01 == 2048)) &&
    (ne11 == 1 || ne11 == 8) && ne12 >= 1 && ne12 <= 8 &&
    ids->ne[0] == 8 && ids->ne[1] == ne12 && ids->type == GGML_TYPE_I32 &&
    src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
    !dst->src[3] && nth > 0 && nth <= 256 && QROX_SUPPORTED) {
    struct qrox_span spans[64];
    const uint32_t count = qrox_plan(ne01, ne12, ith, nth, spans);
    GGML_ASSERT(ggml_row_size(GGML_TYPE_Q8_K, ne00) <= 4096);
#ifdef __cplusplus
    alignas(64) unsigned char scratch[4096];
#else
    _Alignas(64) unsigned char scratch[4096];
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
        if (type == GGML_TYPE_Q5_K && ne00 == 512 && ne12 > 1) {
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
        QROX_DOT
    }
    return;
}
#endif
#undef QROX_DOT
#undef QROX_SUPPORTED
