// Compare native projection results with and without compaction.
#include "ggml.h"
#include "ggml-cpu.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static void run(int rows, int n, int distinct, int threads, int k=2048, bool q8=false, int repeats=1) {
    auto *ctx = ggml_init({160u<<20, nullptr, false});
    auto *w = ggml_new_tensor_2d(ctx, q8 ? GGML_TYPE_Q8_0 : GGML_TYPE_BF16, k, rows);
    auto *x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
    auto *y = ggml_mul_mat(ctx, w, x);
    auto *g = ggml_new_graph(ctx);
    ggml_build_forward_expand(g, y);
    std::mt19937 rng(42);
    auto draw = [&] { return (int(rng()%2001)-1000)*0.00041f; };
    if (q8) {
        std::vector<float> block(k);
        for (int i=0; i<rows; ++i) {
            for (float & v:block) v=draw();
            ggml_quantize_chunk(w->type,block.data(),(char*)w->data+i*w->nb[1],0,1,k,nullptr);
        }
    } else for (int i=0; i<rows*2048; ++i) ((ggml_bf16_t*)w->data)[i] = ggml_fp32_to_bf16(draw());
    for (int i=0; i<n; ++i) {
        auto *v = (float*)x->data+i*k;
        if (i>=distinct) std::memcpy(v, (float*)x->data+(i%distinct)*k, x->nb[1]);
        else for (int j=0; j<k; ++j) v[j] = (n==31 || n==65) && j%128==0 ? 0 : draw();
    }
    std::vector<float> ref(rows*n);
    size_t scratch = 0;
    printf("q8=%d k=%d threads=%d rows=%d n=%d unique=%d",q8,k,threads,rows,n,distinct);
    for (bool reuse : {false,true}) {
        if (q8) setenv("QROX_REUSE_Q8",reuse ? "1" : "0",1);
        ggml_set_name(w, q8 ? "blk.0.attn_qkv_gate.weight" : !reuse ? "reference" : rows==8192 ? "blk.0.ple_key.weight" : "blk.0.ple_value.weight");
        auto plan = ggml_graph_plan(g,threads,nullptr);
        if (!reuse) scratch = plan.work_size;
        else if (plan.work_size <= scratch) std::abort();
        std::vector<uint8_t> mem(plan.work_size);
        plan.work_data = mem.data();
        std::vector<double> times;
        for (int i=repeats>1 ? -1 : 0; i<repeats; ++i) {
            auto start = std::chrono::steady_clock::now();
            if (ggml_graph_compute(g,&plan)!=GGML_STATUS_SUCCESS) std::abort();
            if (i>=0) times.push_back(std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count());
        }
        std::sort(times.begin(),times.end());
        printf(" %s_ms=%.3f",reuse?"reuse":"base",times[times.size()/2]);
        if (!reuse) std::memcpy(ref.data(),y->data,ggml_nbytes(y));
        else if (std::memcmp(ref.data(),y->data,ggml_nbytes(y))) {
            puts(" mismatch"); std::exit(1);
        }
    }
    puts(" identical");
    ggml_free(ctx);
}
// Run successive graphs on the same pool, including collisions, a single
// new row, a completely cached batch and a change of weight storage.
static void cache_test(int rows, int threads) {
    constexpr int n=32, k=2048;
    auto *ctx = ggml_init({100u<<20, nullptr, false});
    auto *w = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, k, rows);
    auto *other = ggml_dup_tensor(ctx,w);
    auto *x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
    auto *y = ggml_mul_mat(ctx,w,x);
    auto *g = ggml_new_graph(ctx);
    ggml_build_forward_expand(g,y);
    auto params = ggml_threadpool_params_default(threads);
    auto *pool = ggml_threadpool_new(&params);
    std::mt19937 rng(123);
    auto draw = [&] { return (int(rng()%2001)-1000)*0.00041f; };
    for (auto *weight : {w,other})
        for (int i=0; i<k*rows; ++i) ((ggml_bf16_t*)weight->data)[i]=ggml_fp32_to_bf16(draw());
    std::vector<float> ref(n*rows);
    auto *v = (float *)x->data;
    for (int i=0; i<k*n; ++i) v[i]=draw();
    for (int step=0; step<7; ++step) {
        if (step==1) for (int i=1; i<n; ++i) std::memcpy(v+i*k,v,k*sizeof(float));
        if (step==3) v[k+1]+=1; // same hash, different full input
        if (step==4) std::swap(w->data,other->data);
        if (step==5) for (int i=0; i<k*n; ++i) v[i]=i%128==0 ? 0 : draw();
        for (bool reuse : {false,true}) {
            ggml_set_name(w,!reuse ? "ref" : rows==8192 ? "blk.0.ple_key.weight" : "blk.0.ple_value.weight");
            auto plan=ggml_graph_plan(g,threads,pool);
            std::vector<uint8_t> scratch(plan.work_size);
            plan.work_data=scratch.data();
            std::memset(y->data,0xff,ggml_nbytes(y));
            if (ggml_graph_compute(g,&plan)!=GGML_STATUS_SUCCESS) std::abort();
            if (!reuse) std::memcpy(ref.data(),y->data,ggml_nbytes(y));
            else if (std::memcmp(ref.data(),y->data,ggml_nbytes(y))) {
                std::fprintf(stderr,"cache mismatch at step %d\n",step);
                std::exit(1);
            }
        }
    }
    ggml_threadpool_free(pool);
    ggml_free(ctx);
    printf("cache rows=%d threads=%d identical\n",rows,threads);
}

int main(int argc, char **argv) {
    ggml_cpu_init();
    if (argc==2 && !std::strcmp(argv[1],"--wide")) {
        setenv("QROX_PLE_REUSE","1",1);
        run(2048,1025,1025,6);
        run(2048,4096,2049,6);
        run(8192,1152,330,6);
        run(8192,2046,350,6);
        return 0;
    }
    if (argc==2 && !std::strcmp(argv[1],"--cache")) {
        setenv("QROX_PLE_REUSE","1",1);
        setenv("QROX_PLE_CACHE","1",1);
        for (int t : {2,7}) for (int rows : {2048,8192}) cache_test(rows,t);
        return 0;
    }
    if (argc==2 && !std::strcmp(argv[1],"--q8-bench")) {
        for (int distinct : {72,371,510}) run(12288,510,distinct,2,2048,true,7);
        for (int distinct : {371,510}) run(260,510,distinct,2,8192,true,7);
        return 0;
    }
    for (int t : {2,7}) {
        run(2048,16,16,t);
        run(2048,31,13,t);
        run(2048,32,1,t);
        run(2048,32,2,t);
        run(2048,32,3,t);
        run(8192,128,63,t);
        run(8192,510,221,t);
        run(260,32,1,t,8192,true);
        run(512,65,23,t,2048,true);
        run(512,32,32,t,2048,true);
        run(512,32,29,t,2048,true);
        run(512,32,28,t,2048,true);
        run(2048,85,39,t,4096,true);
        run(12288,510,371,t,2048,true);
    }
}
