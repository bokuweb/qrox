// Qwen4 PLE and index projections. One cache line holds two BF16
// coefficients for each of 16 outputs. No extra weight storage.
class qrox_bf16 final : public tensor_traits_base {
    static constexpr int K=2048;
    int repack(ggml_tensor *w,const void *data,size_t bytes) override {
        GGML_ASSERT(bytes==ggml_nbytes(w) && w->ne[0]==K && w->ne[1]%16==0);
        auto *dst=(ggml_bf16_t*)w->data;
        auto *src=(const ggml_bf16_t*)data;
        for(int r=0;r<w->ne[1];r+=16)
            for(int k=0;k<K;k+=2)
                for(int j=0;j<16;++j)
                    memcpy(dst+r*K+k*16+2*j,src+(r+j)*K+k,4);
        fprintf(stderr,"QROX_PACKED_BF16 %s\n",w->name);
        return 0;
    }
    template<int N> static inline void project(const ggml_bf16_t *w,const ggml_bf16_t *x,float *out,int rows) {
#if defined(__AVX512BF16__)
        constexpr int chains=N==1 ? 8 : N<=3 ? 4 : N<=6 ? 2 : 1;
        __m512 sums[chains][N]={};
        for(int k=0;k<K;k+=2*chains) {
            for(int c=0;c<chains;++c) {
                const int z=k+2*c;
                const auto weights=(__m512bh)_mm512_loadu_si512(w+16*z);
                for(int n=0;n<N;++n) {
                    int32_t pair;
                    memcpy(&pair,x+n*K+z,4);
                    sums[c][n]=_mm512_dpbf16_ps(sums[c][n],weights,(__m512bh)_mm512_set1_epi32(pair));
                }
            }
        }
        for(int n=0;n<N;++n) {
            for(int step=chains/2;step;step/=2)
                for(int c=0;c<step;++c) sums[c][n]=_mm512_add_ps(sums[c][n],sums[c+step][n]);
            _mm512_storeu_ps(out+n*rows,sums[0][n]);
        }
#else
        for(int n=0;n<N;++n) for(int r=0;r<16;++r) {
            double sum=0;
            for(int k=0;k<K;++k)
                sum+=ggml_bf16_to_fp32(w[(k/2)*32+r*2+k%2])*ggml_bf16_to_fp32(x[n*K+k]);
            out[n*rows+r]=float(sum);
        }
#endif
    }
    static bool reuse(const ggml_tensor *op) {
        const auto n=ggml_nrows(op->src[1]);
        if(n<16 || n>1024 || op->src[0]->ne[1]<2048) return false;
        static const bool enabled=[] {
            auto *v=std::getenv("QROX_PLE_REUSE");
            return v && !strcmp(v,"1");
        }();
        return enabled;
    }
    // Only full tiles use identical reduction trees. Keep the tail at its
    // original offset. A hash hit always requires a full BF16 comparison.
    static void compact(ggml_bf16_t *in,int full,int *map) {
        int table[2048]={}, count=0;
        for(int i=0;i<full;++i) {
            auto *x=in+i*K;
            uint32_t h=0;
            for(int j=0;j<K;j+=128) {
                uint32_t pair;
                memcpy(&pair,x+j,4);
                h=(h^pair)*2654435761u;
            }
            int slot=h>>21;
            while(table[slot] && memcmp(x,in+(table[slot]-1)*K,K*sizeof(*x)))
                slot=(slot+1)&2047;
            if(!table[slot]) {
                if(i!=count) memcpy(in+count*K,x,K*sizeof(*x));
                table[slot]=++count;
            }
            map[i]=table[slot]-1;
        }
        map[full]=count;
    }
    bool work_size(int,const ggml_tensor *op,size_t &size) override {
        if(op->op!=GGML_OP_MUL_MAT) return false;
        size=ggml_nelements(op->src[1])*sizeof(ggml_bf16_t);
        if(reuse(op)) size+=(ggml_nrows(op->src[1])+1)*sizeof(int);
        return true;
    }
    bool compute_forward(ggml_compute_params *params,ggml_tensor *op) override {
        size_t bytes;
        if(!work_size(params->nth,op,bytes)) return false;
        auto *w=op->src[0], *x=op->src[1];
        GGML_ASSERT(x->type==GGML_TYPE_F32 && x->nb[0]==4 && op->type==GGML_TYPE_F32 &&
                    ggml_is_contiguous(op) && bytes<=params->wsize);
        int rows=w->ne[1], n=ggml_nrows(x), ith=params->ith,nth=params->nth;
        auto *in=(ggml_bf16_t*)params->wdata;
        for(int i=ith;i<n;i+=nth) {
            auto *p=(char*)x->data+(i%x->ne[1])*x->nb[1]+
                    (i/x->ne[1]%x->ne[2])*x->nb[2]+(i/x->ne[1]/x->ne[2])*x->nb[3];
            ggml_fp32_to_bf16_row((const float*)p,in+i*K,K);
        }
        ggml_barrier(params->threadpool);
        const int full=n/8*8;
        int *map=nullptr;
        int tiles=full/8;
        if(reuse(op)) {
            map=(int*)(in+n*K);
            if(!ith) compact(in,full,map);
            ggml_barrier(params->threadpool);
            tiles=(map[full]+7)/8;
        }
        const int groups=tiles+(n!=full), total=rows/16*groups;
        for(int t=total*ith/nth;t<total*(ith+1)/nth;++t) {
            int r=t/groups*16, col=t%groups*8;
            if(col==tiles*8) col=full;
            auto *a=(const ggml_bf16_t*)w->data+r*K;
            auto *b=in+col*K;
            auto *y=(float*)op->data+col*rows+r;
            switch(std::min(n-col,8)) {
#define QROX_BF_CASE(N) case N: project<N>(a,b,y,rows); break
                QROX_BF_CASE(1); QROX_BF_CASE(2); QROX_BF_CASE(3); QROX_BF_CASE(4);
                QROX_BF_CASE(5); QROX_BF_CASE(6); QROX_BF_CASE(7); QROX_BF_CASE(8);
#undef QROX_BF_CASE
            }
        }
        if(map && map[full]<full) {
            ggml_barrier(params->threadpool);
            // Each worker owns a row stripe. Descending order preserves
            // sources because the compact index never exceeds the original.
            const int lo=rows*ith/nth,hi=rows*(ith+1)/nth;
            auto *out=(float*)op->data+lo;
            for(int i=full-1;i>=0;--i) if(map[i]!=i)
                memcpy(out+i*rows,out+map[i]*rows,(hi-lo)*sizeof(float));
        }
        return true;
    }
};
