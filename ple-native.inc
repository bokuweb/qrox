// Native CPU prefill. Keep the original mul_mat kernel and its own scratch
// separate from our compact F32 rows. The map is shared by this graph only.
static int qrox_ple_slots(int64_t n) { return n > 1024 ? 8192 : 2048; }

static size_t qrox_ple_space(const struct ggml_tensor * y) {
    const struct ggml_tensor * w = y->src[0], * x = y->src[1];
    const bool q8=w->type==GGML_TYPE_Q8_0;
    if (q8) {
        if (w->ne[0]>8192 || w->ne[1]>12288 || w->ne[1]<256 ||
            x->ne[1]<32 || ggml_get_op_params_i32(y,1)!=0) return 0;
    } else if (w->type != GGML_TYPE_BF16 || w->ne[0] != 2048 ||
        (w->ne[1] != 8192 && w->ne[1] != 2048) ||
        (!strstr(w->name, ".ple_key.weight") && !strstr(w->name, ".ple_value.weight"))) return 0;
    if (x->ne[1] < 16 || x->ne[1] > (q8 ? 1024 : 4096) || x->type != GGML_TYPE_F32 ||
        y->type != GGML_TYPE_F32 || y->src[2] || !ggml_is_matrix(w) ||
        !ggml_is_matrix(x) || !ggml_is_contiguous(x) || !ggml_is_contiguous(y)) return 0;
    const char * flag = getenv(q8 ? "QROX_REUSE_Q8" : "QROX_PLE_REUSE");
    return flag && !strcmp(flag, "1") ?
        ggml_nbytes(x) + GGML_PAD((x->ne[1]+1+qrox_ple_slots(x->ne[1]))*sizeof(int),64) : 0;
}

// Opt-in for a single immutable model per threadpool. Each projection owns
// 1024 direct-mapped slots. No input or output points into a previous graph.
struct qrox_ple_cache {
    const void * weights;
    bool valid[1024];
    float data[];
};

static uint32_t qrox_ple_hash(const float * row, int stride, int k) {
    uint32_t h = 0;
    for (int j=0; j<k; j+=stride) {
        uint32_t bits;
        memcpy(&bits, row+j, sizeof(bits));
        h = (h ^ bits)*2654435761u;
    }
    return h;
}

static bool qrox_ple_native(const struct ggml_compute_params * p, struct ggml_tensor * y) {
    const size_t space = qrox_ple_space(y);
    if (!space || p->use_ref || p->wsize < space) return false;
    const struct ggml_tensor * x = y->src[1];
    const int n = x->ne[1], rows = y->ne[0];
    const int k=x->ne[0];
    const bool q8=y->src[0]->type==GGML_TYPE_Q8_0;
    float * compact = (float *)p->wdata;
    int * map = (int *)(compact + n*k);
    const float * input = (const float *)x->data;
    const int index = rows == 8192;
    const char * flag = q8 ? NULL : getenv("QROX_PLE_CACHE");
    const bool use_cache = flag && !strcmp(flag,"1");
    if (!p->ith) {
        struct qrox_ple_cache * cache = NULL;
        if (use_cache) {
            cache = p->threadpool->ple_cache[index];
            if (!cache) {
                cache = calloc(1, sizeof(*cache)+1024ull*(k+rows)*sizeof(float));
                p->threadpool->ple_cache[index] = cache;
            }
            if (cache && cache->weights != y->src[0]->data) {
                memset(cache->valid,0,sizeof(cache->valid));
                cache->weights = y->src[0]->data;
            }
        }
        const int slots = qrox_ple_slots(n);
        int * table = map+n+1;
        memset(table,0,slots*sizeof(int));
        int count = 0, hits = 0;
        for (int i=0; i<n; ++i) {
            const float * row = input + i*k;
            uint32_t h = qrox_ple_hash(row, q8 ? k/4 : 128, k);
            int slot = h >> (slots == 8192 ? 19 : 21);
            while (table[slot] && memcmp(row, input+(table[slot]-1)*k, x->nb[1]))
                slot = (slot+1)&(slots-1);
            if (!table[slot]) {
                table[slot] = i+1;
                int id = h >> 22;
                if (cache && cache->valid[id] &&
                    !memcmp(row,cache->data+id*(k+rows),x->nb[1])) {
                    map[i] = -1-id;
                    ++hits;
                    continue;
                }
                map[i] = count++;
                // Even perfect reuse of all remaining rows would save < 1/8.
                if (q8 && count*8>7*n) { count=n; break; }
            } else map[i] = map[table[slot]-1];
        }
        if (count<n) {
            int next=0;
            for (int i=0; i<n; ++i)
                if (map[i]==next) {
                    memcpy(compact+next*k, input+i*k, x->nb[1]);
                    ++next;
                }
        }
        // llamafile_sgemm rejects n=1. Keep the same accumulation order
        // as the original multi-column projection even for all-equal input.
        if (count == 1) {
            memcpy(compact+k, compact, x->nb[1]);
            count = 2;
        }
        map[n] = count;
        if (cache && getenv("QROX_TRACE")) fprintf(stderr,"QROX_PLE_CACHE %d %d %d %d\n", rows,n,hits,count);
        if (q8 && getenv("QROX_TRACE")) fprintf(stderr, "QROX_REUSE_Q8 %d %d %d %d\n", k, rows, n, count);
        else if (!q8 && getenv("QROX_TRACE")) fprintf(stderr, "QROX_PLE_NATIVE %d %d %d\n", rows, n, count);
    }
    ggml_barrier(p->threadpool);
    const int count = map[n];
    struct qrox_ple_cache * cache = use_cache ? p->threadpool->ple_cache[index] : NULL;
    if (count == n && !cache) { ggml_barrier(p->threadpool); return false; }
    struct ggml_tensor src = *x, dst = *y;
    src.data = count == n ? x->data : compact;
    src.ne[1] = dst.ne[1] = count;
    src.nb[2] = src.nb[3] = count*src.nb[1];
    dst.nb[2] = dst.nb[3] = count*dst.nb[1];
    dst.src[1] = &src;
    struct ggml_compute_params inner = *p;
    inner.wdata = (char *)p->wdata + space;
    inner.wsize -= space;
    if (count) ggml_compute_forward_mul_mat(&inner, &dst);
    ggml_barrier(p->threadpool);
    // In reverse order each source is still intact. Workers own disjoint stripes.
    const int lo = rows*p->ith/p->nth, hi = rows*(p->ith+1)/p->nth;
    float * out = (float *)y->data + lo;
    for (int i=n-1; i>=0; --i) {
        if (map[i]==i) continue;
        const float * from = map[i]<0 ? cache->data+(-1-map[i])*(k+rows)+k+lo : out+map[i]*rows;
        memcpy(out+i*rows, from, (hi-lo)*sizeof(float));
    }
    if (cache) {
        // Readers must finish before replacing a colliding entry.
        ggml_barrier(p->threadpool);
        if (!p->ith) {
            int next = 0;
            for (int i=0; i<n; ++i) {
                if (map[i]!=next) continue;
                ++next;
                int id = qrox_ple_hash(input+i*k,128,k)>>22;
                float * entry = cache->data+id*(k+rows);
                memcpy(entry,input+i*k,x->nb[1]);
                memcpy(entry+k,out+i*rows,rows*sizeof(float));
                cache->valid[id] = true;
            }
        }
    }
    return true;
}
