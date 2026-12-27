// Native CPU prefill. Keep the original mul_mat kernel and its own scratch
// separate from our compact F32 rows. The map is shared by this graph only.
static size_t qrox_ple_space(const struct ggml_tensor * y) {
    const struct ggml_tensor * w = y->src[0], * x = y->src[1];
    if (w->type != GGML_TYPE_BF16 || w->ne[0] != 2048 ||
        (w->ne[1] != 8192 && w->ne[1] != 2048) ||
        x->ne[1] < 16 || x->ne[1] > 1024 || x->type != GGML_TYPE_F32 ||
        y->type != GGML_TYPE_F32 || y->src[2] || !ggml_is_matrix(w) ||
        !ggml_is_matrix(x) || !ggml_is_contiguous(x) || !ggml_is_contiguous(y) ||
        (!strstr(w->name, ".ple_key.weight") && !strstr(w->name, ".ple_value.weight"))) return 0;
    const char * flag = getenv("QROX_PLE_REUSE");
    return flag && !strcmp(flag, "1") ?
        ggml_nbytes(x) + GGML_PAD((x->ne[1]+1)*sizeof(int),64) : 0;
}

static bool qrox_ple_native(const struct ggml_compute_params * p, struct ggml_tensor * y) {
    const size_t space = qrox_ple_space(y);
    if (!space || p->use_ref || p->wsize < space) return false;
    const struct ggml_tensor * x = y->src[1];
    const int n = x->ne[1], rows = y->ne[0];
    float * compact = (float *)p->wdata;
    int * map = (int *)(compact + n*2048);
    if (!p->ith) {
        int table[2048] = {0}, count = 0;
        for (int i=0; i<n; ++i) {
            const float * row = (const float *)x->data + i*2048;
            uint32_t h = 0;
            for (int j=0; j<2048; j+=128) {
                uint32_t bits;
                memcpy(&bits, row+j, sizeof(bits));
                h = (h ^ bits)*2654435761u;
            }
            int slot = h >> 21;
            while (table[slot] && memcmp(row, compact+(table[slot]-1)*2048, x->nb[1]))
                slot = (slot+1)&2047;
            if (!table[slot]) {
                memcpy(compact + count*2048, row, x->nb[1]);
                table[slot] = ++count;
            }
            map[i] = table[slot]-1;
        }
        // llamafile_sgemm rejects n=1. Keep the same accumulation order
        // as the original multi-column projection even for all-equal input.
        if (count == 1) {
            memcpy(compact+2048, compact, x->nb[1]);
            count = 2;
        }
        map[n] = count;
        if (getenv("QROX_TRACE")) fprintf(stderr, "QROX_PLE_NATIVE %d %d %d\n", rows, n, count);
    }
    ggml_barrier(p->threadpool);
    const int count = map[n];
    if (count == n) { ggml_barrier(p->threadpool); return false; }
    struct ggml_tensor src = *x, dst = *y;
    src.data = compact;
    src.ne[1] = dst.ne[1] = count;
    src.nb[2] = src.nb[3] = count*src.nb[1];
    dst.nb[2] = dst.nb[3] = count*dst.nb[1];
    dst.src[1] = &src;
    struct ggml_compute_params inner = *p;
    inner.wdata = (char *)p->wdata + space;
    inner.wsize -= space;
    ggml_compute_forward_mul_mat(&inner, &dst);
    ggml_barrier(p->threadpool);
    // In reverse order each source is still intact. Workers own disjoint stripes.
    const int lo = rows*p->ith/p->nth, hi = rows*(p->ith+1)/p->nth;
    float * out = (float *)y->data + lo;
    for (int i=n-1; i>=0; --i)
        if (map[i]!=i) memcpy(out+i*rows, out+map[i]*rows, (hi-lo)*sizeof(float));
    return true;
}
