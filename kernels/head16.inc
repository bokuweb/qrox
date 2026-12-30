// ggml owns the panel storage. Only the output projection uses this layout.
extern "C" bool qrox_head16_available();
extern "C" bool qrox_head16_pack(const void *, void *, size_t);
extern "C" bool qrox_head16_mv(const void *, const void *, float *, size_t);

class qrox_head16 final : public tensor_traits_base {
public:
    int repack(ggml_tensor *w, const void *data, size_t bytes) override {
        if (bytes != ggml_nbytes(w) || !qrox_head16_pack(data, w->data, w->ne[1])) return -1;
        fprintf(stderr, "qrox: Rust Nano head16 packed %zu bytes\n", bytes);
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
        auto *q = (block_q8_0 *) p->wdata;
        const int n = ggml_nrows(x), rows = w->ne[1];
        auto quant = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float;
        for (int c = p->ith; c < n; c += p->nth) {
            auto src = (const char *) x->data + (c % x->ne[1]) * x->nb[1]
                     + (c / x->ne[1] % x->ne[2]) * x->nb[2] + (c / x->ne[1] / x->ne[2]) * x->nb[3];
            quant((const float *) src, q + c * 96, 3072);
        }
        ggml_barrier(p->threadpool);
        const int first = rows / 16 * p->ith / p->nth;
        const int last = rows / 16 * (p->ith + 1) / p->nth;
        // Reuse a 51 KiB panel across columns while it is hot.
        for (int i = first; i < last; ) {
            const int count = n == 1 ? last - i : 1;
            for (int c = 0; c < n; ++c) {
                GGML_ASSERT(qrox_head16_mv((const char *) w->data + i * 16 * w->nb[1], q + c * 96,
                    (float *) op->data + size_t(c) * rows + i * 16, count * 16));
            }
            i += count;
        }
        return true;
    }
};
