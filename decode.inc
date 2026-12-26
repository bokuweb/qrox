// Included in both ordinary and interleaved ggml MUL_MAT_ID paths.
// QROX_DOT computes [start,end) from one selected matrix and Q8_K vector.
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
        QROX_DOT
    }
    return;
}
#undef QROX_DOT
#undef QROX_SUPPORTED
