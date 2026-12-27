// Compare ggml Q8_0/BF16 and qrox CPU_REPACK against identical activations.
#include "ggml.h"
#include "ggml-cpu.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
#include "repack-test.hpp"

using Clock=std::chrono::steady_clock;
#include "dense-stream.hpp"
static void run(int k,int rows,int nth,int reps,ggml_threadpool *pool,bool bf=false) {
    auto *ctx=ggml_init({(size_t(k)*rows*(bf?64:34)/32)+((bf?128ULL:64ULL)<<20),nullptr,false});
    auto *w=ggml_new_tensor_2d(ctx,bf?GGML_TYPE_BF16:GGML_TYPE_Q8_0,k,rows);
    std::mt19937 rng(42);
    auto draw=[&] {return (int(rng()%2001)-1000)/1024.f;};
    std::vector<float> chunk(16*k);
    for(int r=0;r<rows;r+=16) {
        std::generate(chunk.begin(),chunk.end(),draw);
        ggml_quantize_chunk(w->type,chunk.data(),(char*)w->data+r*w->nb[1],0,std::min(16,rows-r),k,nullptr);
    }
    auto *packed=w;
    auto begin=Clock::now();
    auto buf=install_pack(ctx,packed);
    printf("repack K=%d rows=%d ms=%.2f\n",k,rows,std::chrono::duration<double,std::milli>(Clock::now()-begin).count());
    if(!bf && rows>=32 && rows%16==0) {
        using Gather=bool (*)(const ggml_tensor *,const int32_t *,int,void *);
        auto gather=(Gather)ggml_backend_reg_get_proc_address(ggml_backend_cpu_reg(),"qrox_gather_q8");
        const int32_t ids[]={rows-1,0,16,15,1,16};
        const int32_t bad[]={-1,rows};
        std::vector<uint8_t> result(6*w->nb[1]);
        if(!gather || gather(w,ids,6,result.data()) || gather(packed,bad,1,result.data()) ||
           gather(packed,bad+1,1,result.data()) || !gather(packed,ids,6,result.data())) std::abort();
        for(int i=0;i<6;++i) if(memcmp(result.data()+i*w->nb[1],
            (const uint8_t *)w->data+ids[i]*w->nb[1],w->nb[1])) std::abort();
    }
    const char *ple=getenv("QROX_PLE_ROUTES");
    const bool edges=getenv("QROX_Q8_EDGES");
    const std::vector<int> batches=ple ? std::vector<int>{16,31,127,510} : edges
        ? std::vector<int>{6,7,8,9,10,11,12,13,14,15,16,17,18,20,21,23,24,31,36,37}
        : std::vector<int>{1,2,3,4,5,6,7,8,17,128,512};
    for(int b:batches) {
        if(getenv("QROX_SHORT_SIX") && b!=6 && !(getenv("QROX_SHORT_BATCH") && b<6)) continue;
        if(!bf && b==512) continue;
        if(!edges && getenv("QROX_PREFILL_ONLY") && b<16) continue;
        if(!ple && bf && rows>128 && b!=1 && b!=6 && b!=128 && b!=512) continue;
        if(getenv("QROX_SOLO") && b!=1) continue;
        if(rows>32768 && b>6) break;
        if(reps==1 && b==128) break;
        auto *x=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,k,b);
        std::generate_n((float*)x->data,k*b,draw);
        if(ple) {
            auto *f=fopen(ple,"r");
            if(!f) std::abort();
            auto *v=(float*)x->data;
            for(int i=0;i<b;++i) {
                int j;
                if(fscanf(f,"%d",&j)!=1 || j<0 || j>i) std::abort();
                if(b==16) j=0;
                if(b==31) j=i%10;
                if(j<i) memcpy(v+i*k,v+j*k,k*sizeof(float));
            }
            fclose(f);
            // Deliberate hash collisions, including one near-duplicate.
            if(b==31) for(int i=0;i<10;++i) {
                memcpy(v+i*k,v,(k-1)*sizeof(float));
                v[i*k+k-1]=float(i);
            }
        }
        if(getenv("QROX_QUANT_EDGES")) {
            float *v=(float*)x->data;
            std::fill_n(v,32,0.f);
            for(int j=0;j<32;++j) v[32+j]=(j%2 ? -1 : 1)*(j+0.5f)/128.f;
            v[32]=127.f/128.f;
        }
        ggml_tensor *y[2];
        ggml_cgraph *g[2];
        ggml_cplan plan[2];
        std::vector<uint8_t> work[2];
        std::vector<double> us[2];
        for(int j=0;j<2;++j) {
            y[j]=ggml_mul_mat(ctx,j?packed:w,x);
            g[j]=ggml_new_graph(ctx);
            ggml_build_forward_expand(g[j],y[j]);
            plan[j]=ggml_graph_plan(g[j],nth,pool);
            work[j].resize(plan[j].work_size);
            plan[j].work_data=work[j].data();
        }
        const int runs=b>16?std::max(1,reps/4):reps;
        for(int i=-1;i<runs;++i) for(int m=0;m<2;++m) {
            int j=m^(i&1);
            auto start=Clock::now();
            if(ggml_graph_compute(g[j],plan+j)!=GGML_STATUS_SUCCESS) std::abort();
            if(i>=0) us[j].push_back(std::chrono::duration<double,std::micro>(Clock::now()-start).count());
        }
        float error=0; double d2=0,a2=0;
        for(int i=0;i<rows*b;++i) {
            float a=((float*)y[0]->data)[i],z=((float*)y[1]->data)[i];
            float diff=std::abs(a-z);
            d2+=double(diff)*diff; a2+=double(a)*a;
            if(!(diff<=(bf?0.0005f:0.0001f)+0.000003f*std::abs(a))) {
                fprintf(stderr,"Mismatch K=%d B=%d index=%d base=%g packed=%g abs=%g\n",k,b,i,a,z,diff);
                std::exit(1);
            }
            error=std::max(error,diff);
        }
        for(auto &v:us) std::sort(v.begin(),v.end());
        double a=us[0][runs/2],z=us[1][runs/2];
        if(bf && !(d2<=4e-12*a2)) std::abort();
        if(bf) printf("BF16 rel_l2=%g ",sqrt(d2/a2));
        else printf("Q8 ");
        printf("K=%d rows=%d B=%d max_abs=%g base_us=%.1f packed_us=%.1f %.3fx\n",k,rows,b,error,a,z,a/z);
        if(const char *path=getenv("QROX_DUMP_DENSE")) {
            static FILE *dump=fopen(path,"wb");
            if(!dump || fwrite(y[1]->data,sizeof(float),size_t(rows)*b,dump)!=size_t(rows)*b ||
               fflush(dump)) std::abort();
        }
        fflush(stdout);
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}
int main(int argc,char **argv) {
    int nth=argc>1?atoi(argv[1]):2,reps=argc>2?atoi(argv[2]):1;
    if(nth<1 || nth>256 || reps<1) return 2;
    ggml_cpu_init();
    auto params=ggml_threadpool_params_default(nth);
    auto *pool=ggml_threadpool_new(&params);
    if(getenv("QROX_BF16") && strcmp(getenv("QROX_BF16"),"0")) {
        for(int r:{128,512,2048,8192}) if(!getenv("QROX_PLE_ROUTES") || r>=2048) run(2048,r,nth,reps,pool,true);
        ggml_threadpool_free(pool);
        return 0;
    }
    if(getenv("QROX_SHORT_SIX") || getenv("QROX_HALF_TEST")) {
        // One tile per two workers models the HC 256-row / 32-worker ratio.
        // Also check full shapes, including the non-tiled HC tail.
        run(8192,16,nth,reps,pool);
        run(2048,16,nth,reps,pool);
        if(getenv("QROX_HALF_TEST")) run(8192,256,nth,reps,pool);
        run(8192,260,nth,reps,pool);
        run(2048,64,nth,reps,pool);
        ggml_threadpool_free(pool);
        return 0;
    }
    if(getenv("QROX_Q8_EDGES")) {
        run(8192,260,nth,reps,pool);
        run(256,48,nth,reps,pool);
        run(256,8192,nth,reps,pool);
        run(2048,64,nth,reps,pool);
        run(4096,96,nth,reps,pool);
        ggml_threadpool_free(pool);
        return 0;
    }
    if(getenv("QROX_STREAM")) {
        stream(nth,reps,pool);
        ggml_threadpool_free(pool);
        return 0;
    }
    run(256,8192,nth,reps,pool);
    run(512,2048,nth,reps,pool);
    run(2048,512,nth,reps,pool);
    run(4096,2048,nth,reps,pool);
    run(8192,256,nth,reps,pool);
    run(8192,260,nth,reps,pool);
    run(2048,64,nth,reps,pool);
    if(reps>1) {
        run(2048,8192,nth,reps,pool);
        run(2048,12288,nth,reps,pool);
    }
    if(getenv("QROX_OUTPUT")) run(2048,248320,nth,reps,pool);
    ggml_threadpool_free(pool);
}
