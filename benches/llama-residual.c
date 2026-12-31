// Reference-only adapter for the pinned llama.h callback ABI, CPU, little endian.
// Usage: llama-residual FIRST_SHARD OUTPUT_FILE 0|1 < prompt.ids
#include "llama.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static float last[40][8192];
static bool seen[40];
static float *all;
// With QROX_REFERENCE_PREFILL, capture a prompt followed by teacher-forced
// one-token decode steps. Keep every row in the original layer-major format.
static int width, batch_start, batch_rows;

static bool capture(struct ggml_tensor *t, bool ask, void *unused) {
    (void) unused;
    int layer;
    char extra;
    if (sscanf(t->name, "l_last-%d%c", &layer, &extra) != 1 ||
        layer < 0 || layer >= 40 || ggml_nelements(t) == 0) return false;
    if (ask) return true;
    if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) ||
        ggml_nelements(t) % 8192 != 0) abort();
    // Each microbatch overwrites the previous one. Unscored batches may
    // have an empty last layer when only the final position needs logits.
    memcpy(last[layer], (float *) t->data + ggml_nelements(t) - 8192, sizeof last[layer]);
    if (all) {
        int rows = ggml_nelements(t) / 8192;
        if (rows != batch_rows && !(layer == 39 && rows == 1)) abort();
        memcpy(all + (layer * width + batch_start + batch_rows - rows) * 8192, t->data, rows * sizeof last[layer]);
    }
    seen[layer] = true;
    return true;
}

int main(int argc, char **argv) {
    if (argc != 4 || (strcmp(argv[3], "0") && strcmp(argv[3], "1"))) return 1;
    llama_token ids[2048];
    int n = 0, id;
    while (scanf("%d", &id) == 1) {
        if (n == 2048 || id < 0) return 1;
        ids[n++] = id;
    }
    if (!feof(stdin) || n == 0) return 1;
    int prefill = n;
    const char *prefix = getenv("QROX_REFERENCE_PREFILL");
    if (prefix) {
        char *end;
        long value = strtol(prefix, &end, 10);
        if (*end || value < 1 || value > n || value > 512) return 1;
        prefill = (int) value;
    }
    if (getenv("QROX_ISOLATE_LAYERS")) {
        if (n > 512) return 1;
        width = n;
        all = calloc(n, sizeof last);
        if (!all) return 1;
    }
    const char *flash = getenv("QROX_REFERENCE_FLASH");
    if (flash && strcmp(flash, "auto") && strcmp(flash, "off")) {
        fprintf(stderr, "QROX_REFERENCE_FLASH expects auto or off\n");
        return 1;
    }
    llama_backend_init();
    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.use_extra_bufts = atoi(argv[3]);
    struct llama_model *m = llama_model_load_from_file(argv[1], mp);
    if (!m) return 2;
    int vocab = llama_vocab_n_tokens(llama_model_get_vocab(m));
    for (int i = 0; i < n; i++) if (ids[i] >= vocab) return 1;
    struct llama_context_params cp = llama_context_default_params();
    cp.n_threads = cp.n_threads_batch = 4;
    cp.n_ctx = cp.n_batch = 2048;
    cp.n_ubatch = 512;
    if (flash) cp.flash_attn_type = !strcmp(flash, "auto")
        ? LLAMA_FLASH_ATTN_TYPE_AUTO : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.cb_eval = capture;
    struct llama_context *ctx = llama_init_from_model(m, cp);
    if (!ctx) return 2;
    for (batch_start = 0; batch_start < n; batch_start += batch_rows) {
        batch_rows = batch_start == 0 ? prefill : 1;
        memset(seen, 0, sizeof seen);
        if (llama_decode(ctx, llama_batch_get_one(ids + batch_start, batch_rows))) return 2;
        for (int i = 0; i < 40; i++) if (!seen[i]) return 3;
    }
    const float *x = llama_get_logits_ith(ctx, -1);
    int best = 0, second = -1;
    for (int i = 1; i < vocab; i++) {
        if (x[i] > x[best]) { second = best; best = i; }
        else if (second == -1 || x[i] > x[second]) second = i;
    }
    printf("best=%d %.6f second=%d %.6f\n", best, x[best], second, x[second]);
    FILE *out = fopen(argv[2], "wb");
    size_t count = all ? n : 1;
    const void *data = all ? (void *) all : (void *) last;
    if (!out || fwrite(data, sizeof last, count, out) != count || fclose(out)) return 4;
    free(all);
    llama_free(ctx);
    llama_model_free(m);
    llama_backend_free();
}
