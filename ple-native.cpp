// Compare native projection results with and without compaction.
#include "ggml.h"
#include "ggml-cpu.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static void run(int rows, int n, int distinct, int threads) {
    auto *ctx = ggml_init({160u<<20, nullptr, false});
    auto *w = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, 2048, rows);
    auto *x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, n);
    auto *y = ggml_mul_mat(ctx, w, x);
    auto *g = ggml_new_graph(ctx);
    ggml_build_forward_expand(g, y);
    std::mt19937 rng(42);
    auto draw = [&] { return (int(rng()%2001)-1000)*0.00041f; };
    for (int i=0; i<rows*2048; ++i) ((ggml_bf16_t*)w->data)[i] = ggml_fp32_to_bf16(draw());
    for (int i=0; i<n; ++i) {
        auto *v = (float*)x->data+i*2048;
        if (i>=distinct) std::memcpy(v, (float*)x->data+(i%distinct)*2048, x->nb[1]);
        else for (int k=0; k<2048; ++k) v[k] = n==31 && k%128==0 ? 0 : draw();
    }
    std::vector<float> ref(rows*n);
    size_t scratch = 0;
    printf("threads=%d rows=%d n=%d unique=%d",threads,rows,n,distinct);
    for (bool reuse : {false,true}) {
        ggml_set_name(w, !reuse ? "reference" : rows==8192 ? "blk.0.ple_key.weight" : "blk.0.ple_value.weight");
        auto plan = ggml_graph_plan(g,threads,nullptr);
        if (!reuse) scratch = plan.work_size;
        else if (plan.work_size <= scratch) std::abort();
        std::vector<uint8_t> mem(plan.work_size);
        plan.work_data = mem.data();
        auto start = std::chrono::steady_clock::now();
        if (ggml_graph_compute(g,&plan)!=GGML_STATUS_SUCCESS) std::abort();
        printf(" %s_ms=%.3f",reuse?"reuse":"base",std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count());
        if (!reuse) std::memcpy(ref.data(),y->data,ggml_nbytes(y));
        else if (std::memcmp(ref.data(),y->data,ggml_nbytes(y))) {
            puts(" mismatch"); std::exit(1);
        }
    }
    puts(" identical");
    ggml_free(ctx);
}
int main() {
    ggml_cpu_init();
    for (int t : {2,7}) {
        run(2048,16,16,t);
        run(2048,31,13,t);
        run(2048,32,1,t);
        run(2048,32,2,t);
        run(2048,32,3,t);
        run(8192,128,63,t);
        run(8192,510,221,t);
    }
}
