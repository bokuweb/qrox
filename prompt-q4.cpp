// Synthetic Qwen4 fused QKV. Use identical source weights and activations for all paths.
#include "ggml.h"
#include "ggml-cpu.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
#include "repack-test.hpp"

int main(int argc, char **argv) {
    int nth=argc>1?atoi(argv[1]):2;
    if(nth<1 || nth>256) return 2;
    ggml_cpu_init();
    auto params=ggml_threadpool_params_default(nth);
    auto *pool=ggml_threadpool_new(&params);
    constexpr int k=2048, rows=12288;
    auto *ctx=ggml_init({192u<<20,nullptr,false});
    auto *w=ggml_new_tensor_2d(ctx,GGML_TYPE_Q8_0,k,rows);
    auto *q=ggml_new_tensor_2d(ctx,GGML_TYPE_Q4_0,k,rows);
    std::mt19937 rng(42);
    auto draw=[&] {return (int(rng()%2001)-1000)/1024.f;};
    std::vector<float> tmp(64*k);
    for(int r=0;r<rows;r+=64) {
        std::generate(tmp.begin(),tmp.end(),draw);
        auto *src=(char*)w->data+r*w->nb[1];
        ggml_quantize_chunk(w->type,tmp.data(),src,0,64,k,nullptr);
        ggml_get_type_traits(w->type)->to_float(src,tmp.data(),64*k);
        ggml_quantize_chunk(q->type,tmp.data(),(char*)q->data+r*q->nb[1],0,64,k,nullptr);
    }
    auto *packed=w;
    auto buf=install_pack(ctx,packed);
    for(int b:{51,128,510}) {
        auto *x=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,k,b);
        std::generate_n((float*)x->data,k*b,draw);
        ggml_tensor *y[]={ggml_mul_mat(ctx,w,x),ggml_mul_mat(ctx,q,x),ggml_mul_mat(ctx,packed,x)};
        ggml_cgraph *g[3];
        ggml_cplan plan[3];
        std::vector<uint8_t> work[3];
        std::vector<double> us[3];
        for(int j=0;j<3;++j) {
            g[j]=ggml_new_graph(ctx);
            ggml_build_forward_expand(g[j],y[j]);
            plan[j]=ggml_graph_plan(g[j],nth,pool);
            work[j].resize(plan[j].work_size);
            plan[j].work_data=work[j].data();
        }
        using clock=std::chrono::steady_clock;
        for(int i=0;i<10;++i) for(int m=0;m<3;++m) {
            int j=(i+m)%3;
            auto start=clock::now();
            if(ggml_graph_compute(g[j],plan+j)!=GGML_STATUS_SUCCESS) std::abort();
            if(i) us[j].push_back(std::chrono::duration<double,std::micro>(clock::now()-start).count());
        }
        double d2=0,a2=0;
        for(int i=0;i<rows*b;++i) {
            float a=((float*)y[0]->data)[i],z=((float*)y[1]->data)[i],p=((float*)y[2]->data)[i];
            if(!(std::abs(a-p)<=0.0001f+0.000003f*std::abs(a))) std::abort();
            d2+=double(a-z)*(a-z); a2+=double(a)*a;
        }
        if(!std::isfinite(d2) || !(a2>0)) std::abort();
        for(auto &v:us) std::sort(v.begin(),v.end());
        printf("projection B=%d threads=%d native_us=%.1f q4_us=%.1f packed_us=%.1f q4_rel_l2=%.6f\n",
               b,nth,us[0][4],us[1][4],us[2][4],sqrt(d2/a2));
        fflush(stdout);
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_threadpool_free(pool);
}
