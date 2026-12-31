// Rotating, deterministic expert sets. Time graph execution only, with a persistent pool.
#include "ggml.h"
#include "ggml-cpu.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <string>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>
#include "repack-test.hpp"

// Synthetic ledger, first 512 tokens of 39 layers (last layer prunes outputs).
static std::vector<uint8_t> routes, replay;
static int replay_width = 6;
static int prompt_k = 8;
static bool load_routes(const char *path, std::vector<uint8_t>& routes, int stride, int count) {
    FILE *f=fopen(path,"rb");
    if(!f) return false;
    if(fseek(f,0,SEEK_END)!=0) { fclose(f); return false; }
    long bytes=ftell(f);
    if(bytes<8*stride || bytes%stride || bytes>16*1024*1024 || (count && bytes!=stride*count)) {
        fclose(f); return false;
    }
    rewind(f);
    routes.resize(bytes);
    bool ok=fread(routes.data(),1,routes.size(),f)==routes.size() && fgetc(f)==EOF && !ferror(f);
    fclose(f);
    for(size_t i=0;i<routes.size();i+=8)
        for(int j=1;j<8;++j)
            for(int k=0;k<j;++k)
                if(routes[i+j]==routes[i+k]) return false;
    return ok;
}

static void run(ggml_type type, int k, int rows, int threads, int reps, ggml_threadpool *pool) {
    auto *ctx = ggml_init({384ULL << 20, nullptr, false});
    auto *w = ggml_new_tensor_3d(ctx,type,k,rows,256);
    std::mt19937 rng(1234);
    auto draw = [&] { return (int(rng()%2001)-1000)/1024.f; };
    std::vector<float> data(k*rows);
    // Initialize all pages. Eight different sets of values, 256 distinct addresses.
    for (int e=0; e<256; ++e) {
        auto *p = (char*)w->data + e*w->nb[2];
        if (e<8) {
            std::generate(data.begin(),data.end(),draw);
            ggml_quantize_chunk(type,data.data(),p,0,rows,k,nullptr);
        } else {
            std::copy_n((char*)w->data + (e%8)*w->nb[2],w->nb[2],p);
        }
    }
    ggml_backend_buffer_t buf=nullptr;
    if(pack_type(type) && getenv("PROFILE_PACK")) buf=install_pack(ctx,w);
    const bool masked=getenv("PROFILE_MASK_HALF")!=nullptr;
    const bool wide=getenv("PROFILE_PREFILL")!=nullptr;
    for (int b : {1,replay_width,128,512}) {
        if(getenv("PROFILE_DECODE") && b>8) continue;
        if(!getenv("PROFILE_ALL_BATCHES") && (wide ? b<128 : b==512)) continue;
        int iterations=b>=128?std::max(3,reps/16):reps;
        const int used = b >= 128 ? prompt_k : 8;
        auto *x = ggml_new_tensor_3d(ctx,GGML_TYPE_F32,k,k==512 ? used : 1,b);
        // Draw identical retained inputs across budgets, including the down projection.
        for(int t=0;t<b;++t) {
            const int n=k*(k==512 ? used : 1);
            std::generate_n((float*)x->data+t*n,n,draw);
            if(k==512) rng.discard((8-used)*k);
        }
        auto *ids = ggml_new_tensor_2d(ctx,GGML_TYPE_I32,used,b);
        auto *y = ggml_mul_mat_id(ctx,w,x,ids);
        auto *g = ggml_new_graph(ctx);
        ggml_build_forward_expand(g,y);
        auto plan = ggml_graph_plan(g,threads,pool);
        std::vector<uint8_t> work(plan.work_size);
        plan.work_data=work.data();
        const bool concentrated=b>=128 && getenv("PROFILE_CONCENTRATED");
        std::vector<int> order(b==8 && getenv("PROFILE_HOT") ? 32 : concentrated ? 128 : 256);
        std::iota(order.begin(),order.end(),0);
        if(concentrated) for(int &id : order) id*=2;
        std::vector<double> us;
        const char *directory=getenv("PROFILE_REFERENCE");
        bool write=getenv("PROFILE_WRITE")!=nullptr;
        FILE *file=nullptr;
        if(directory && pack_type(type)) {
            auto name=std::string(directory)+"/ref_"+ggml_type_name(type)+"_"+std::to_string(k)+"_"+std::to_string(b);
            file=fopen(name.c_str(),write?"wb":"rb");
            if(!file) std::abort();
        }
        std::vector<float> ref(ggml_nelements(y));
        const char *join=getenv("QROX_COMPARE_JOIN");
        const char *look=getenv("QROX_COMPARE_LOOK");
        const char *group=getenv("QROX_COMPARE_GROUP");
        const char *iq=getenv("QROX_COMPARE_IQ");
        const float tolerance=(iq && std::string(iq)=="1") || (group && std::string(group)=="1") || (join && std::string(join)=="1") || (look && std::string(look)=="1") ? 0.0f : 0.0001f;
        const auto enabled=[](const char *key) {
            const char *value=getenv(key);
            return value && std::string(value)=="1";
        };
        const bool strict=enabled("QROX_COMPARE_SHARED6") || enabled("QROX_COMPARE_SIX") || enabled("QROX_COMPARE_MINS") || enabled("QROX_COMPARE_ALIGN");
        float max_error=0;
        uint64_t hash=1469598103934665603ULL;
        for (int i=b>=128?-2:-8; i<iterations; ++i) {
            if(!replay.empty() && b==replay_width) {
                const int stride=8*b;
                const int64_t count=replay.size()/stride;
                const int64_t row=i<0 ? count+i : (2LL*i+1)*count/(2LL*iterations);
                std::copy_n(replay.begin()+row*stride,stride,(int32_t*)ids->data);
            } else if(!routes.empty() && b>=128) {
                // Stratified layers. Reuse the same routes for both backends and all formats.
                int layer=i<0 ? 39+i : (2*i+1)*39/(2*iterations);
                for(int t=0;t<b;++t)
                    std::copy_n(routes.begin()+(layer*512+t)*8,used,(int32_t*)ids->data+t*used);
            } else for (int t=0;t<b;++t) {
                std::shuffle(order.begin(),order.end(),rng);
                std::copy_n(order.begin(),8,(int32_t*)ids->data+8*t);
            }
            if(masked && b>=128) {
                for(int t=0;t<b;++t)
                    std::fill_n((int32_t*)ids->data+t*used+used/2,used/2,-1);
            }
            using clock=std::chrono::steady_clock;
            auto start=clock::now();
            if (ggml_graph_compute(g,&plan)!=GGML_STATUS_SUCCESS) std::abort();
            auto end=clock::now();
            if (i>=0) us.push_back(std::chrono::duration<double,std::micro>(end-start).count());
            if(file && write) {
                if(fwrite(y->data,1,ggml_nbytes(y),file)!=ggml_nbytes(y)) std::abort();
            } else if(file) {
                if(fread(ref.data(),1,ggml_nbytes(y),file)!=ggml_nbytes(y)) std::abort();
                if(strict && std::memcmp(ref.data(),y->data,ggml_nbytes(y))) {
                    fprintf(stderr,"Bit mismatch %s K=%d B=%d iteration=%d\n",ggml_type_name(type),k,b,i);
                    std::exit(1);
                }
                for(size_t j=0;j<ref.size();++j) {
                    float d=std::abs(ref[j]-((float*)y->data)[j]);
                    if(!(d<=tolerance)) {
                        fprintf(stderr,"K-quant mismatch K=%d B=%d iteration=%d index=%zu abs=%g\n",k,b,i,j,d);
                        std::exit(1);
                    }
                    max_error=std::max(max_error,d);
                }
            }
            for (size_t j=0;j<ggml_nbytes(y);++j)
                hash=(hash^((unsigned char*)y->data)[j])*1099511628211ULL;
        }
        const bool verified=file && !write;
        if(file) {
            if(!write && fgetc(file)!=EOF) std::abort();
            if(fclose(file)!=0) std::abort();
            if(verified) fprintf(stderr,"%s K=%d B=%d max_abs=%g\n",ggml_type_name(type),k,b,max_error);
        }
        std::sort(us.begin(),us.end());
        printf("%s,%d,%d,%d,%.3f,%.3f,%llx,%.9g\n",ggml_type_name(type),k,b,threads,
               us[us.size()/2],us[us.size()*95/100],(unsigned long long)hash,verified?max_error:-1.f);
        fflush(stdout);
    }
    if(buf) ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}
int main(int argc,char **argv) {
    int nth=argc>1?atoi(argv[1]):8, reps=argc>2?atoi(argv[2]):100;
    if (nth<1 || nth>256 || reps<1) return 2;
    if(const char *path=getenv("PROFILE_ROUTES")) {
        if(!load_routes(path,routes,512*8,39) || getenv("PROFILE_CONCENTRATED")) {
            fprintf(stderr,"Invalid or conflicting route fixture %s\n",path);
            return 2;
        }
    }
    if(const char *value=getenv("PROFILE_PROMPT_EXPERTS")) {
        if(routes.empty() || (strcmp(value,"4") && strcmp(value,"6") && strcmp(value,"8"))) return 2;
        prompt_k=atoi(value);
    }
    // Validate the same stride used for warmup and timed rows.
    const char *five=getenv("PROFILE_FIVE"), *six=getenv("PROFILE_SIX"), *eight=getenv("PROFILE_EIGHT");
    if((five!=nullptr)+(six!=nullptr)+(eight!=nullptr)>1) return 2;
    replay_width=five ? 5 : six ? 6 : (eight || getenv("PROFILE_PAIR")) ? 8 : 6;
    if(const char *path=five ? five : six ? six : eight) {
        if(!load_routes(path,replay,8*replay_width,0) || getenv("PROFILE_CONCENTRATED")) {
            fprintf(stderr,"Invalid or conflicting decode fixture %s\n",path);
            return 2;
        }
        fprintf(stderr,"Width %d records: %zu\n",replay_width,replay.size()/(8*replay_width));
    }
    ggml_cpu_init();
    auto params=ggml_threadpool_params_default(nth);
    auto *pool=ggml_threadpool_new(&params);
    puts("type,k,b,threads,median_us,p95_us,checksum,verified_max_abs");
    if (getenv("PROFILE_PAIR")) {
        const auto type=getenv("PROFILE_PAIR_Q5") ? GGML_TYPE_Q5_K : GGML_TYPE_Q6_K;
        run(type,2048,512,nth,reps,pool);
        run(type,512,2048,nth,reps,pool);
        ggml_threadpool_free(pool);
        return 0;
    }
    for (auto t : {GGML_TYPE_IQ4_XS,GGML_TYPE_Q4_K,GGML_TYPE_Q5_K}) run(t,2048,512,nth,reps,pool);
    if(getenv("PROFILE_Q6")) run(GGML_TYPE_Q6_K,2048,512,nth,reps,pool);
    for (auto t : {GGML_TYPE_Q5_K,GGML_TYPE_Q6_K}) run(t,512,2048,nth,reps,pool);
    ggml_threadpool_free(pool);
}
