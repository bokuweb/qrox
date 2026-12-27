#include "ggml.h"
#include "ggml-cpu.h"
#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"
#include "kernels/q6.hpp"
#include "kernels/iq4.hpp"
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
#if QROX_VNNI
            if(qrox::fold_enabled()) return qrox::folded_rows<N>(p.data(),nb,ys,outs,0,rows,N<=6 && !std::getenv("QROX_GROUP_BIAS"));
#endif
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
    if constexpr(N>=4) {
        const char *group=std::getenv("QROX_GROUP_BIAS");
        if(qrox::fold_enabled() && group && !std::strcmp(group,"1")) {
            // Force the short-batch fallback on the same inputs, including
            // every partial group. The grouped correction must be bit exact.
            float *baseline[N];
            for(int t=0;t<N;++t) baseline[t]=ref[t];
            qrox::folded_rows<N>(p.data(),nb,ys,baseline,0,rows,true);
            for(int t=0;t<N;++t) if(std::memcmp(ref[t],out[t],rows*sizeof(float))) {
                fprintf(stderr,"grouped correction mismatch k=%d N=%d t=%d\n",k,N,t);
                std::exit(1);
            }
            printf(" grouped_exact=1");
        }
    }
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
#if QROX_VNNI
        if (qrox::fold_enabled()) qrox::folded_rows<1>(&pair,1,ys,outs,0,2,true);
        else
#endif
            qrox::dot<1>(&pair,1,ys,outs,0);
        if (out[0]!=ref[0] || out[1]!=ref[1]) {
            fprintf(stderr,"Word dot failed: block=%zu sign=%d bit=%d\n",sizeof(P),sign,bit);
            std::exit(1);
        }
    }
}
// Use one active group so that the integer result is exactly representable
// in FP32. Decode the original GGUF independently of the repacker.
template<class Block,class Packed> void check_groups(ggml_type type) {
    std::mt19937 rng(47);
    for(int trial=0;trial<64;++trial) {
        Block blocks[2];
        for(auto &b:blocks) {
            auto *bytes=reinterpret_cast<unsigned char*>(&b);
            for(size_t i=0;i<sizeof(b);++i) bytes[i]=rng();
            if constexpr(std::is_same_v<Block,block_q5_K>) {
                uint16_t one=ggml_fp32_to_fp16(1);
                std::memcpy(bytes,&one,2);
                std::memcpy(bytes+2,&one,2);
            } else b.d=ggml_fp32_to_fp16(1);
            if constexpr(std::is_same_v<Block,block_q6_K>) {
                for(int j=0;j<16;++j) b.scales[j]=(trial+j)%2 ? -128 : 127;
            }
        }
        Packed p;
        qrox::pack(&p,blocks,2,1);
        float weights[512];
        ggml_get_type_traits(type)->to_float(blocks,weights,512);
        for(int g=0;g<8;++g) {
            block_q8_K x[4]={};
            const block_q8_K *ys[4];
            float out[4][2], *outs[4];
            for(int t=0;t<4;++t) {
                ys[t]=x+t;
                outs[t]=out[t];
                x[t].d=1;
                for(int i=g*32;i<g*32+32;++i) {
                    x[t].qs[i]=t==0 ? -128 : t==1 ? 127 : int(rng()%256)-128;
                    x[t].bsums[i/16]+=x[t].qs[i];
                }
            }
            qrox::dot<4>(&p,1,ys,outs,0);
            if constexpr(std::is_same_v<Block,block_iq4_xs>) {
                float alt[4][2], *dest[]={alt[0],alt[1],alt[2],alt[3]};
                qrox::dot<4,true>(&p,1,ys,dest,0);
                if(std::memcmp(out,alt,sizeof(out))) std::abort();
#if QROX_VNNI
                for(auto &input:x) qrox::bias_iq_input(input);
                qrox::dot<4,true,true>(&p,1,ys,dest,0);
                if(std::memcmp(out,alt,sizeof(out))) std::abort();
                qrox::dot<4,true,true,true>(&p,1,ys,dest,0);
                if(std::memcmp(out,alt,sizeof(out))) std::abort();
                for(auto &input:x) qrox::bias_iq_input(input);
#endif
            }
            float native[4][2];
            if constexpr(!std::is_same_v<Block,block_iq4_xs>) {
                float *dest[]={native[0],native[1],native[2],native[3]};
                for(int l=0;l<2;++l) qrox::native_dot<4>(blocks+l,1,ys,dest,l);
            }
            for(int t=0;t<4;++t) for(int l=0;l<2;++l) {
                int ref=0;
                for(int i=g*32;i<g*32+32;++i) ref+=int(weights[256*l+i])*x[t].qs[i];
                if constexpr(!std::is_same_v<Block,block_iq4_xs>) {
                    if(native[t][l]!=float(ref)) {
                        fprintf(stderr,"native %s group %d input %d expected %d got %g\n",ggml_type_name(type),g,t,ref,native[t][l]);
                        std::exit(1);
                    }
                }
                if(out[t][l]!=float(ref)) {
                    fprintf(stderr,"%s group %d input %d expected %d got %g\n",ggml_type_name(type),g,t,ref,out[t][l]);
                    std::exit(1);
                }
            }
        }
    }
    printf("PASS %s group extremes\n",ggml_type_name(type));
}
int main() {
    check_groups<block_iq4_xs,qrox::PairIQ>(GGML_TYPE_IQ4_XS);
    check_groups<block_q6_K,qrox::Pair6>(GGML_TYPE_Q6_K);
    ggml_cpu_init();
    check_groups<block_q5_K,qrox::Pair>(GGML_TYPE_Q5_K);
    extremes<qrox::Pair4>(); extremes<qrox::Pair>();
#if QROX_VNNI
    if(qrox::fold_enabled()) {
        test<5,true>(2048);test<6,true>(2048);test<7,true>(2048);test<8,true>(2048);
        for(int k:{512,2048}) {test<5>(k);test<6>(k);test<7>(k);test<8>(k);}
    }
#endif
    test<1,true>(2048);test<2,true>(2048);test<3,true>(2048);test<4,true>(2048);
    for(int k:{512,2048}) {test<1>(k);test<2>(k);test<3>(k);test<4>(k);}
}
