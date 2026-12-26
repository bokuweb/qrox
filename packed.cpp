#include "ggml.h"
#include "ggml-cpu.h"
#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"
#include "kernels/q5.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <random>
#include <vector>

template<int N,bool Q4=false> void test(int k) {
    constexpr auto type=Q4 ? GGML_TYPE_Q4_K : GGML_TYPE_Q5_K;
    using Block=std::conditional_t<Q4,block_q4_K,block_q5_K>;
    using Packed=std::conditional_t<Q4,qrox::Pair4,qrox::Pair>;
    const int nb=k/256, rows=1048576/k;
    std::vector<Block> w(rows*nb);
    std::vector<Packed> p(rows*nb/2);
    std::mt19937 rng(7);
    std::vector<float> a(rows*k);
    std::generate(a.begin(),a.end(),[&] {return (int(rng()%2001)-1000)/1024.f;});
    ggml_quantize_chunk(type,a.data(),w.data(),0,rows,k,nullptr);
    qrox::pack(p.data(),w.data(),rows,nb);
    block_q8_K x[N][8];
    const block_q8_K *ys[N];
    float out[N][2048], ref[N][2048], *outs[N];
    for(int t=0;t<N;t++) {
        ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float(a.data()+t*k,x[t],k);
        ys[t]=x[t]; outs[t]=out[t];
    }
    auto dot=ggml_get_type_traits_cpu(type)->vec_dot;
    auto run=[&](bool packed) {
        if(packed) {
            for(int r=0;r<rows;r+=2) qrox::dot<N>(&p[r/2*nb],nb,ys,outs,r);
        } else {
            for(int t=0;t<N;t++) for(int r=0;r<rows;r++)
                dot(k,&ref[t][r],0,&w[r*nb],0,x[t],0,1);
        }
    };
    run(false);run(true);
    float err=0;
    for(int t=0;t<N;t++) for(int r=0;r<rows;r++) {
        float d=std::abs(out[t][r]-ref[t][r]);
        if(!(d<=0.0001f+0.000001f*std::abs(ref[t][r]))) {
            fprintf(stderr,"k=%d row=%d t=%d got=%g expected=%g\n",k,r,t,out[t][r],ref[t][r]);
            std::exit(1);
        }
        err=std::max(err,d);
    }
    printf("packed %s K=%d N=%d max_abs=%g VNNI=%d",ggml_type_name(type),k,N,err,QROX_VNNI);
#if QROX_VNNI
    std::vector<double> samples[2];
    for(int i=0;i<100;i++) {
        using clock=std::chrono::steady_clock;
        int mode=(i^(i>>1))&1;
        auto start=clock::now();
        run(mode);
        asm volatile("" ::: "memory");
        samples[mode].push_back(std::chrono::duration<double,std::micro>(clock::now()-start).count());
    }
    for(auto &v:samples) std::sort(v.begin(),v.end());
    printf(" vec_dot_us=%.1f packed_us=%.1f %.3fx",samples[0][25],samples[1][25],samples[0][25]/samples[1][25]);
#endif
    puts("");
}
// Exercise signed word bounds and every packed scale/minimum bit position.
template<class P> void extremes() {
    P pair{};
    std::memset(pair.low,255,sizeof(pair.low));
    if constexpr (std::is_same_v<P,qrox::Pair>)
        std::memset(pair.high,255,sizeof(pair.high));
    block_q8_K x{};
    x.d=1;
    const block_q8_K *ys[]={&x};
    float out[2],ref[2],*outs[]={out};
    for (auto &m:pair.meta) m.d=m.min=0x3c00; // FP16 one
    for (int sign:{-128,127}) for (int bit=-1;bit<192;++bit) {
        for (int i=0;i<256;++i) x.qs[i]=i<128 || bit<0 ? sign : -1-sign;
        for (int i=0;i<16;++i) x.bsums[i]=16*x.qs[i*16];
        for (auto &m:pair.meta) std::memset(m.scales,bit<0 ? 255 : 0,12);
        if (bit>=0) pair.meta[bit/96].scales[bit%96/8]=1<<(bit%8);
        qrox::reference(&pair,1,&x,ref);
        qrox::dot<1>(&pair,1,ys,outs,0);
        if (out[0]!=ref[0] || out[1]!=ref[1]) {
            fprintf(stderr,"Word dot failed: block=%zu sign=%d bit=%d\n",sizeof(P),sign,bit);
            std::exit(1);
        }
    }
}
int main() {
    ggml_cpu_init();
    extremes<qrox::Pair4>(); extremes<qrox::Pair>();
    test<1,true>(2048);test<2,true>(2048);test<3,true>(2048);test<4,true>(2048);
    for(int k:{512,2048}) {test<1>(k);test<2>(k);test<3>(k);test<4>(k);}
}
