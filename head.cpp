// Alternate full and screened projections on the same packed output tensor.
// With a GGUF shard, byte offset and F32 inputs, replay real activations.
#include "ggml.h"
#include "ggml-cpu.h"
#include "repack-test.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <vector>

int main(int argc,char **argv) {
    if(argc!=3 && argc!=6) return 2;
    const int nth=atoi(argv[1]), reps=atoi(argv[2]);
    if(nth<1 || nth>256 || reps<1) return 2;
    constexpr int K=2048,V=248320;
    const auto prefix=std::getenv("QROX_GREEDY_HEAD");
    if(!prefix) return 2;
    int columns=1;
    if(auto *value=std::getenv("QROX_HEAD_COLUMNS")) columns=atoi(value);
    const bool verify=!std::strcmp(prefix,"verify-signrows");
    if(columns<1 || columns>6 || (columns>1 && !verify)) return 2;
    const int expected=columns>5 ? V : (verify || !std::strcmp(prefix,"signrows")) ? 128*32 : !std::strcmp(prefix,"sign") ? 48*16*32 : 512*(std::strcmp(prefix,"half")==0 ? nth : 32);
    ggml_cpu_init();
    auto *ctx=ggml_init({size_t(600)<<20,nullptr,false});
    auto *w=ggml_new_tensor_2d(ctx,GGML_TYPE_Q8_0,K,V);
    auto *x=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,K,columns);
    std::mt19937 rng(42);
    auto draw=[&] {return (int(rng()%2001)-1000)/1024.f;};
    std::ifstream inputs;
    if(argc==6) {
        std::ifstream file(argv[3],std::ios::binary);
        if(!file.seekg(atoll(argv[4])).read((char*)w->data,ggml_nbytes(w))) return 3;
        inputs.open(argv[5],std::ios::binary);
    } else {
        std::vector<float> part(16*K);
        for(int r=0;r<V;r+=16) {
            std::generate(part.begin(),part.end(),draw);
            ggml_quantize_chunk(w->type,part.data(),(char*)w->data+r*w->nb[1],0,16,K,nullptr);
        }
    }
    auto buf=install_pack(ctx,w);
    auto params=ggml_threadpool_params_default(nth);
    auto *pool=ggml_threadpool_new(&params);
    auto *y=ggml_mul_mat(ctx,w,x);
    auto *g=ggml_new_graph(ctx);
    ggml_build_forward_expand(g,y);
    auto plan=ggml_graph_plan(g,nth,pool);
    std::vector<uint8_t> work(plan.work_size);
    plan.work_data=work.data();
    std::vector<double> us[2];
    std::vector<float> result[2];
    int hits=0;
    for(int i=-1;i<reps;i++) {
        if(argc==6 && i>=0) {
            if(!inputs.read((char*)x->data,ggml_nbytes(x))) return 4;
        } else std::generate_n((float*)x->data,K*columns,draw);
        for(int j=0;j<2;j++) {
            int mode=j^(i&1);
            ggml_set_name(w,mode?"output.weight":"reference.weight");
            auto start=std::chrono::steady_clock::now();
            if(ggml_graph_compute(g,&plan)!=GGML_STATUS_SUCCESS) std::abort();
            auto elapsed=std::chrono::steady_clock::now()-start;
            if(i>=0) us[mode].push_back(std::chrono::duration<double,std::micro>(elapsed).count());
            result[mode].assign((float*)y->data,(float*)y->data+V*columns);
        }
        for(int c=0;c<columns;++c) {
            int kept=0;
            for(int r=c*V;r<(c+1)*V;r++) {
                if(result[1][r]==-INFINITY) continue;
                if(!std::isfinite(result[1][r]) || result[1][r]!=result[0][r]) std::abort();
                kept++;
            }
            if(kept!=expected) std::abort();
            auto best=[&](int j) {
                auto first=result[j].begin()+c*V;
                return std::max_element(first,first+V)-first;
            };
            if(i>=0) {
                hits+=best(0)==best(1);
                if(argc==6) printf("token %td %td\n",best(0),best(1));
            }
        }
    }
    for(auto &v:us) std::sort(v.begin(),v.end());
    double a=us[0][reps/2],b=us[1][reps/2];
    printf("head threads=%d kept=%d hits=%d/%d full_us=%.1f screen_us=%.1f %.3fx\n",
           nth,expected,hits,reps*columns,a,b,a/b);
    ggml_threadpool_free(pool);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}
