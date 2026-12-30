// ggml owns the panel storage. Nano projections with 24 to 384 Q8_0 blocks per row.
extern "C" bool qrox_head16_available();
extern "C" bool qrox_dot16_pack(const void *, void *, size_t, size_t);
struct qrox_dot_input { int8_t values[32]; float scale; int32_t bias; };
static_assert(sizeof(qrox_dot_input) == 40 && alignof(qrox_dot_input) == 4, "Rust DotInput ABI");
extern "C" void qrox_dot16_prepare(const void *, qrox_dot_input *, size_t);
extern "C" bool qrox_dot16_ready(const void *, const qrox_dot_input *, float *, size_t, size_t, size_t, size_t);
extern "C" bool qrox_dot16_default_input8();
extern "C" bool qrox_dot16_prepare_short(const void *, qrox_dot_input *, size_t, size_t);
extern "C" void qrox_dot16_prepare8(const void *, qrox_dot_input *, size_t);
extern "C" bool qrox_dot16_panels8(const void *, const qrox_dot_input *, float *, size_t, size_t, size_t, size_t);
extern "C" void qrox_dot16_bias(const void *, int32_t *, size_t);
extern "C" bool qrox_dot16(const void *, const void *, const int32_t *, float *, size_t, size_t, size_t, size_t);
extern "C" bool qrox_head16_pack_layout(const void *, void *, size_t, size_t, bool);
extern "C" bool qrox_head16_mv_layout(const void *, const void *, float *, size_t, size_t, bool);

extern "C" bool qrox_head16_pair_layout(const void *, const void *, float *, size_t, size_t, size_t, bool);

static bool qrox_return16_shape(const ggml_tensor *w) {
    if (w->ne[1] != 3072 || std::strncmp(w->name, "blk.", 4)) return false;
    const char *s = std::strchr(w->name + 4, '.');
    if (!s) return false;
    switch (w->ne[0]) {
        case 768:   return !std::strcmp(s, ".ffn_latent_up.weight");
        case 1536:  return !std::strcmp(s, ".attn_output.weight");
        case 4096:  return !std::strcmp(s, ".attn_output.weight") || !std::strcmp(s, ".ffn_down_shexp.weight");
        case 12288: return !std::strcmp(s, ".ffn_down.weight");
        default:    return false;
    }
}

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
    const bool split = [] {
        const char *v = std::getenv("QROX_NANO_SPLIT_Q8");
        return v && !std::strcmp(v, "1");
    }();
    // A model must use the same layout for packing and every decode.
    const bool dot = [] {
        const char *v = std::getenv("QROX_NANO_DOT16");
        return v && !std::strcmp(v, "1");
    }();
    const bool ready = dot && [] {
        const char *v = std::getenv("QROX_NANO_DOT_READY");
        return !v || !std::strcmp(v, "1");
    }();
    const bool interleave = ready && [] {
        const char *v = std::getenv("QROX_NANO_INPUT8");
        return v ? !std::strcmp(v, "1") : qrox_dot16_default_input8();
    }();
    const bool short_input = ready && [] {
        const char *v = std::getenv("QROX_NANO_SHORT8");
        return v && !std::strcmp(v, "1");
    }();
    const bool auto_short = interleave && !std::getenv("QROX_NANO_SHORT8")
                            && qrox_dot16_default_input8();
    const bool wide = ready && [] {
        const char *v = std::getenv("QROX_NANO_PANELS8");
        return v && !std::strcmp(v, "1");
    }();
    // Large output only. Honor PANELS8=0 even with automatic interleaving.
    const bool compact_tail = wide || (interleave && !std::getenv("QROX_NANO_PANELS8")
                                      && qrox_dot16_default_input8());
    const bool lanes = [] {
        const char *v = std::getenv("QROX_NANO_LANES16");
        return v && !std::strcmp(v, "1");
    }();
public:
    int repack(ggml_tensor *w, const void *data, size_t bytes) override {
        if (bytes != ggml_nbytes(w)) return -1;
        if (dot) return qrox_dot16_pack(data, w->data, w->ne[1], w->ne[0] / 32) ? 0 : -1;
        if (!qrox_head16_pack_layout(data, w->data, w->ne[1], w->ne[0] / 32, lanes)) return -1;
        if (w->ne[1] == 262144) fprintf(stderr, "qrox: Rust Nano head16 packed %zu bytes\n", bytes);
        return 0;
    }
    bool work_size(int, const ggml_tensor *op, size_t &size) override {
        if (op->op != GGML_OP_MUL_MAT) return false;
        size = (sizeof(block_q8_0) + (ready ? sizeof(qrox_dot_input) : dot ? sizeof(int32_t) : 0)) * (op->src[0]->ne[0] / 32) * ggml_nrows(op->src[1]);
        return true;
    }
    bool compute_forward(ggml_compute_params *p, ggml_tensor *op) override {
        size_t bytes;
        if (!work_size(p->nth, op, bytes)) return false;
        auto *w = op->src[0], *x = op->src[1];
        GGML_ASSERT(x->type == GGML_TYPE_F32 && x->nb[0] == 4 && x->ne[0] == w->ne[0] &&
                    op->type == GGML_TYPE_F32 && ggml_is_contiguous(op) && bytes <= p->wsize);
        if (dot && p->ith == 0) {
            static const int marker = fprintf(stderr, "qrox: Rust Nano dot16 active\n");
            (void) marker;
        }
        if (!dot && lanes && p->ith == 0) {
            static const int marker = fprintf(stderr, "qrox: Rust Nano lanes16 active\n");
            (void) marker;
        }
        if (p->ith == 0 && w->ne[0] != 3072) {
            static const int marker = fprintf(stderr, "qrox: Rust Nano return16 active\n");
            (void) marker;
        } else if (p->ith == 0 && w->ne[1] != 262144) {
            static const int marker = fprintf(stderr, "qrox: Rust Nano body16 active\n");
            (void) marker;
        } else if (p->ith == 0) {
            static const int marker = fprintf(stderr, "qrox: Rust Nano head16 active\n");
            (void) marker;
        }
        auto *q = (block_q8_0 *) p->wdata;
        const int n = ggml_nrows(x), rows = w->ne[1], blocks = w->ne[0] / 32;
        bool output_panels = compact_tail && rows == 262144 && blocks == 96 && n >= 9 && n <= (wide ? 256 : 64);
#ifdef QROX_GRAPH_TEST
        // Compare identical packed weights and quantized activations in one process.
        const bool linear = std::getenv("QROX_GRAPH_LINEAR") != nullptr;
        if (linear) output_panels = false;
#else
        constexpr bool linear = false;
#endif
        const int full = n / 8 * 8;
        const bool tail = output_panels && n != full;
        const bool panels = output_panels || (!linear && wide && (n == 16 || n == 24 || n == 32));
        // All workers must agree on the activation layout before quantization.
        const bool partial = n >= 5 && n < 8 && (short_input ||
            (!linear && auto_short && blocks == 96 && rows >= 96 * p->nth));
        const bool packed_input = partial || panels || (interleave && n == 8);
        // All supported widths contain an even number of 34-byte blocks.
        auto *bias = dot ? reinterpret_cast<int32_t *>(q + size_t(n) * blocks) : nullptr;
        auto *input = ready ? reinterpret_cast<qrox_dot_input *>(bias) : nullptr;
        auto quant = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float;
        // Short decode batches leave most of a 32-core pool idle until the
        // barrier. Each Q8_0 scale is local to 32 values. Keep at least eight
        // blocks per shard, with no additional synchronization.
#ifdef QROX_GRAPH_TEST
        const bool use_split = split && std::getenv("QROX_GRAPH_SPLIT");
#else
        const bool use_split = split;
#endif
        const int shards = use_split && n > 0 && n < p->nth && blocks >= 16 ? std::min(p->nth / n, blocks / 8) : 1;
        for (int job = p->ith; job < n * shards; job += p->nth) {
            const int c = shards == 1 ? job : job / shards;
            const int part = job - c * shards;
            const int begin = shards == 1 ? 0 : blocks * part / shards;
            const int end = shards == 1 ? blocks : blocks * (part + 1) / shards;
            auto src = (const char *) x->data + (c % x->ne[1]) * x->nb[1]
                     + (c / x->ne[1] % x->ne[2]) * x->nb[2] + (c / x->ne[1] / x->ne[2]) * x->nb[3];
            const size_t offset = size_t(c) * blocks + begin;
            quant((const float *) src + 32 * begin, q + offset, 32 * (end - begin));
            if (tail && c >= full) {
                GGML_ASSERT(qrox_dot16_prepare_short(q + offset, input + full * blocks + begin * (n - full) + c - full, end - begin, n - full));
            } else if (partial) {
                GGML_ASSERT(qrox_dot16_prepare_short(q + offset, input + begin * n + c, end - begin, n));
            } else if (packed_input) {
                qrox_dot16_prepare8(q + offset, input + 8 * (c / 8 * blocks + begin) + c % 8, end - begin);
            } else if (ready) {
                qrox_dot16_prepare(q + offset, input + offset, end - begin);
            } else if (dot) {
                qrox_dot16_bias(q + offset, bias + offset, end - begin);
            }
        }
        ggml_barrier(p->threadpool);
        const int first = rows / 16 * p->ith / p->nth;
        const int last = rows / 16 * (p->ith + 1) / p->nth;
        if (dot) {
            if (last > first) {
                auto panel = (const char *) w->data + first * 16 * w->nb[1];
                auto y = (float *) op->data + first * 16;
                if (ready) {
                    static const int marker = fprintf(stderr, "qrox: Rust Nano dot16 prepared active\n");
                    (void) marker;
                    if (packed_input) {
                        if (partial) {
                            static const int marker_short = fprintf(stderr, "qrox: Rust Nano dot16 short8 active\n");
                            (void) marker_short;
                        } else if (tail) {
                            static const int marker_tail = fprintf(stderr, "qrox: Rust Nano dot16 tail active\n");
                            (void) marker_tail;
                        } else if (panels) {
                            static const int marker_wide = fprintf(stderr, "qrox: Rust Nano dot16 panels8 active\n");
                            (void) marker_wide;
                        } else {
                            static const int marker8 = fprintf(stderr, "qrox: Rust Nano dot16 input8 active\n");
                            (void) marker8;
                        }
                        GGML_ASSERT(qrox_dot16_panels8(panel, input, y, (last - first) * 16, rows, blocks, n));
                    } else GGML_ASSERT(qrox_dot16_ready(panel, input, y, (last - first) * 16, rows, blocks, n));
                } else GGML_ASSERT(qrox_dot16(panel, q, bias, y, (last - first) * 16, rows, blocks, n));
            }
            return true;
        }
        // Reuse one panel across columns while it is hot.
        for (int i = first; i < last; ) {
            const int count = n == 1 ? last - i : 1;
            auto panel = (const char *) w->data + i * 16 * w->nb[1];
            auto y = (float *) op->data + i * 16;
            int c = 0;
            for (; c + 1 < n; c += 2) {
                GGML_ASSERT(qrox_head16_pair_layout(panel, q + c * blocks, y + size_t(c) * rows, count * 16, rows, blocks, lanes));
            }
            if (c < n) {
                GGML_ASSERT(qrox_head16_mv_layout(panel, q + c * blocks, y + size_t(c) * rows, count * 16, blocks, lanes));
            }
            i += count;
        }
        return true;
    }
};
