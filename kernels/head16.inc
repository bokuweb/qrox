// ggml owns the panel storage. Nano projections with 96 Q8_0 blocks per row.
extern "C" bool qrox_head16_available();
extern "C" bool qrox_head16_pack(const void *, void *, size_t);
extern "C" bool qrox_head16_mv(const void *, const void *, float *, size_t);

extern "C" bool qrox_head16_pair(const void *, const void *, float *, size_t, size_t);

static bool qrox_body16_shape(const ggml_tensor *w) {
    if (std::strncmp(w->name, "blk.", 4)) return false;
    const char *s = std::strchr(w->name + 4, '.');
    if (!s) return false;
    switch (w->ne[1]) {
        case 768:   return !std::strcmp(s, ".ffn_latent_down.weight");
        case 1536:  return !std::strcmp(s, ".attn_gate.weight");
        case 3072:  return !std::strcmp(s, ".attn_q.weight");
        case 4096:  return !std::strcmp(s, ".attn_q.weight") || !std::strcmp(s, ".ffn_up_shexp.weight");
        case 4608:  return !std::strcmp(s, ".attn_v.weight");
        case 9216:  return !std::strcmp(s, ".attn_k.weight");
        case 12288: return !std::strcmp(s, ".ffn_up.weight");
        default:    return false;
    }
}

class qrox_head16 final : public tensor_traits_base {
public:
    int repack(ggml_tensor *w, const void *data, size_t bytes) override {
        if (bytes != ggml_nbytes(w) || !qrox_head16_pack(data, w->data, w->ne[1])) return -1;
        if (w->ne[1] == 262144) fprintf(stderr, "qrox: Rust Nano head16 packed %zu bytes\n", bytes);
        return 0;
    }
    bool work_size(int, const ggml_tensor *op, size_t &size) override {
        if (op->op != GGML_OP_MUL_MAT) return false;
        size = sizeof(block_q8_0) * 96 * ggml_nrows(op->src[1]);
        return true;
    }
    bool compute_forward(ggml_compute_params *p, ggml_tensor *op) override {
        size_t bytes;
        if (!work_size(p->nth, op, bytes)) return false;
        auto *w = op->src[0], *x = op->src[1];
        GGML_ASSERT(x->type == GGML_TYPE_F32 && x->nb[0] == 4 && x->ne[0] == 3072 &&
                    op->type == GGML_TYPE_F32 && ggml_is_contiguous(op) && bytes <= p->wsize);
        if (p->ith == 0 && w->ne[1] != 262144) {
            static const int marker = fprintf(stderr, "qrox: Rust Nano body16 active\n");
            (void) marker;
        } else if (p->ith == 0) {
            static const int marker = fprintf(stderr, "qrox: Rust Nano head16 active\n");
            (void) marker;
        }
        auto *q = (block_q8_0 *) p->wdata;
        const int n = ggml_nrows(x), rows = w->ne[1];
        auto quant = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float;
        // A single column fits in L1. Give each worker a private copy
        // so decode does not wait for a quantizer on another core.
        alignas(64) block_q8_0 local[96];
        if (n == 1) {
            q = local;
            quant((const float *) x->data, q, 3072);
        } else {
            for (int c = p->ith; c < n; c += p->nth) {
                auto src = (const char *) x->data + (c % x->ne[1]) * x->nb[1]
                         + (c / x->ne[1] % x->ne[2]) * x->nb[2] + (c / x->ne[1] / x->ne[2]) * x->nb[3];
                quant((const float *) src, q + c * 96, 3072);
            }
            ggml_barrier(p->threadpool);
        }
        const int first = rows / 16 * p->ith / p->nth;
        const int last = rows / 16 * (p->ith + 1) / p->nth;
        // Reuse a 51 KiB panel across columns while it is hot.
        for (int i = first; i < last; ) {
            const int count = n == 1 ? last - i : 1;
            auto panel = (const char *) w->data + i * 16 * w->nb[1];
            auto y = (float *) op->data + i * 16;
            int c = 0;
            for (; c + 1 < n; c += 2) {
                GGML_ASSERT(qrox_head16_pair(panel, q + c * 96, y + size_t(c) * rows, count * 16, rows));
            }
            if (c < n) {
                GGML_ASSERT(qrox_head16_mv(panel, q + c * 96, y + size_t(c) * rows, count * 16));
            }
            i += count;
        }
        return true;
    }
};
