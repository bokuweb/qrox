// Offline candidate selection for greedy Qwen4 output.weight.
#include "sign-head.hpp"
#include "ggml.h"
#include "ggml-cpu.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <functional>
#include <random>
#include <vector>

using namespace qrox_sign;
using Clock=std::chrono::steady_clock;
constexpr int vocab=248320, stride=width/32*34, keep=1024;

static double ms(Clock::time_point t) {
    return std::chrono::duration<double,std::milli>(Clock::now()-t).count();
}

int main(int argc,char **argv) {
    std::mt19937_64 rng(42);
    for(int i=0;i<4096;++i) {
        Bits row={}, input[4]={};
        for(auto &v:row.b) v=i<2?0:rng();
        for(auto &plane:input)
            for(auto &v:plane.b) v=i<2?uint64_t(-i):rng();
        if(dot(row,input)!=reference(row,input)) return 1;
    }
    puts("4096 binary dot checks passed");
    if(argc==1) return 0;
    if(argc<4) {
        fprintf(stderr,"usage: sign-head shard output_offset hidden.f32 ...\n");
        return 2;
    }
    ggml_cpu_init();
    auto q=ggml_get_type_traits_cpu(GGML_TYPE_Q8_0);
    std::vector<unsigned char> weights(stride*vocab);
    std::ifstream f(argv[1],std::ios::binary);
    if(!f.seekg(std::stoll(argv[2])).read((char*)weights.data(),weights.size())) return 3;
    std::vector<Bits> sign(vocab);
    std::vector<float> scale(vocab),exact(vocab),score(vocab);
    std::vector<int> ids(vocab);
    std::vector<float> sample(vocab/16);
    float x[width];
    for(int i=0;i<vocab;++i) {
        ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float(weights.data()+i*stride,x,width);
        float sum=0;
        for(int j=0;j<width;++j) {
            sum+=std::abs(x[j]);
            if(x[j]>0) sign[i].b[j/64]|=uint64_t(1)<<(j%64);
        }
        scale[i]=sum/width;
    }
    for(int a=3;a<argc;++a) {
        std::ifstream in(argv[a],std::ios::binary);
        int n=0,worst=0,hits=0;
        double full=0,screen=0,select=0;
        while(in.read((char*)x,sizeof x)) {
            alignas(64) unsigned char act[stride];
            auto eval=[&](int i) {
                float y;
                q->vec_dot(width,&y,0,weights.data()+i*stride,0,act,0,1);
                return y;
            };
            auto baseline=[&] {
                auto t=Clock::now();
                q->from_float(x,act,width);
                for(int i=0;i<vocab;++i) exact[i]=eval(i);
                full+=ms(t);
            };
            if(n%2==0) baseline();
            auto t=Clock::now();
            Bits input[4]={};
            encode(x,input);
            for(int i=0;i<vocab;++i) score[i]=scale[i]*dot(sign[i],input);
            screen+=ms(t);
            t=Clock::now();
            // The sample's kth score lower-bounds the global kth score.
            // Keep all ties for the final deterministic comparison.
            for(int i=0;i<int(sample.size());++i) sample[i]=score[16*i];
            std::nth_element(sample.begin(),sample.begin()+keep-1,sample.end(),std::greater<float>());
            const float floor=sample[keep-1];
            int count=0;
            for(int i=0;i<vocab;++i) {
                ids[count]=i;
                count+=score[i]>=floor;
            }
            if(count<keep) return 6;
            auto better=[&](int i,int j) {
                return score[i]==score[j]?i<j:score[i]>score[j];
            };
            std::nth_element(ids.begin(),ids.begin()+keep,ids.begin()+count,better);
            q->from_float(x,act,width);
            int winner=ids[0];
            float best=eval(winner);
            for(int j=1;j<keep;++j) {
                int id=ids[j];
                float v=eval(id);
                if(v>best || (v==best && id<winner)) { winner=id; best=v; }
            }
            select+=ms(t);
            if(n%2) baseline();
            const int target=std::max_element(exact.begin(),exact.end())-exact.begin();
            int rank=1;
            for(int i=0;i<vocab;++i) rank+=better(i,target);
            if((rank<=keep)!=(winner==target) || best!=exact[winner]) return 4;
            worst=std::max(worst,rank);
            hits+=winner==target;
            ++n;
        }
        if(!n || !in.eof() || in.gcount()) return 5;
        printf("%s top1=%d/%d worst=%d full_ms=%.3f sign_ms=%.3f rerank_ms=%.3f total_ms=%.3f speedup=%.3fx\n",
               argv[a],hits,n,worst,full/n,screen/n,select/n,(screen+select)/n,full/(screen+select));
        fflush(stdout);
    }
}
