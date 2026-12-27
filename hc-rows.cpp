// Compare stdout byte for byte across QROX_HC_ROWS=0 and 1. Timings go to stderr.
#include "ggml.h"
#include "ggml-cpu.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

int main(int argc, char **argv) {
    int threads = argc > 1 ? std::atoi(argv[1]) : 2;
    if (threads < 1 || threads > 128) return 1;
    std::mt19937 rng(42);
    for (int n : {1, 2, 6, 17, 510}) {
        auto *ctx = ggml_init({120u<<20, nullptr, false});
        auto *x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, n);
        auto *r = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2048, 4, n);
        auto *p = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, n);
        auto *w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, 4);
        for (auto *v : {x, r, p, w})
            for (int i=0; i<ggml_nelements(v); ++i)
                ((float *)v->data)[i] = (int(rng()%2001)-1000)*0.00341f;
        auto *post = ggml_dsv4_hc_post(ctx, x, r, p, nullptr);
        auto *norm = ggml_rms_norm(ctx, r, 1e-6f);
        auto *mul = ggml_mul(ctx, norm, w);
        for (auto *y : {post, norm, mul}) {
            auto *g = ggml_new_graph(ctx);
            ggml_build_forward_expand(g, y);
            auto plan = ggml_graph_plan(g, threads, nullptr);
            std::vector<uint8_t> scratch(plan.work_size);
            plan.work_data = scratch.data();
            std::vector<double> times;
            for (int i=-2; i<9; ++i) {
                auto start=std::chrono::steady_clock::now();
                if (ggml_graph_compute(g,&plan)!=GGML_STATUS_SUCCESS) return 2;
                if (i>=0) times.push_back(std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count());
            }
            std::sort(times.begin(),times.end());
            std::fprintf(stderr,"threads=%d n=%d op=%s us=%.2f\n",threads,n,ggml_op_name(y->op),times[4]);
            if (y == post && n == 1) {
                int split = 0, fused = 0;
                for (int j=0; j<8192; ++j) {
                    float a=((float*)x->data)[j%2048], b=((float*)p->data)[j/2048];
                    float c=((float*)r->data)[j], got=((float*)y->data)[j];
                    volatile float product = a*b;
                    split += got != product+c;
                    fused += got != std::fma(a,b,c);
                }
                std::fprintf(stderr, "post mismatches split=%d fused=%d\n",split,fused);
            }
            if (std::fwrite(y->data,1,ggml_nbytes(y),stdout)!=ggml_nbytes(y)) return 3;
        }
        ggml_free(ctx);
    }
    return std::fflush(stdout)!=0;
}
