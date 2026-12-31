extern "C" bool qrox_head16_available();
extern "C" void qrox_packed_batch(const void *,const void *,float *,size_t,size_t,size_t,size_t);

// Interleave 16 Q8_0 rows. Offset signed weights by 128 at load time,
// then subtract 128 * sum(input) once per block, shared across all rows.
class qrox_dense final : public tensor_traits_base {
    // Store two sets of scales together to keep successive 512-byte
    // weight blocks on cache-line boundaries without adding padding.
    template<int B,int R=16> struct Tile {
        uint8_t qs[B][8][R][4];
        uint16_t d[B][R];
    };
    static_assert(sizeof(Tile<1>)==16*sizeof(block_q8_0));
    static_assert(sizeof(Tile<2>)==32*sizeof(block_q8_0));
    template<int N> static void announce_batch() {
        static const int logged=fprintf(stderr,"qrox: Rust packed Q8 active (%d columns)\n",N);
        (void)logged;
    }
    static bool paired() {
        static const bool enabled=[] {
            const char *v=std::getenv("QROX_Q8_PAIR");
            return v && !std::strcmp(v,"1");
        }();
        return enabled;
    }
    static bool compact(const ggml_tensor *w) {
#if QROX_VNNI && defined(__AVX512VL__)
        static const bool enabled=[] {
            const char *v=std::getenv("QROX_Q8_HALF");
            return v && (!std::strcmp(v,"compact") || !std::strcmp(v,"compact6"));
        }();
        return enabled && w->ne[1]<=260 && w->ne[0]%64==0;
#else
        (void)w;
        return false;
#endif
    }
    template<int B,int R=16> static void read_row(const ggml_tensor *w,int r,block_q8_0 *dst) {
        const int nb=w->ne[0]/32;
        const auto *tiles=static_cast<const Tile<B,R> *>(w->data);
        for(int i=0;i<nb;++i) {
            const auto &t=tiles[(r/R*nb+i)/B];
            memcpy(&dst[i].d,&t.d[i%B][r%R],2);
            for(int j=0;j<8;++j) {
                uint32_t u;
                memcpy(&u,t.qs[i%B][j][r%R],4);
                u^=0x80808080u;
                memcpy(dst[i].qs+4*j,&u,4);
            }
        }
    }
    static bool row_mode() {
        static const bool enabled=[] {
            auto *mode=std::getenv("QROX_GREEDY_HEAD");
            return mode && (!std::strcmp(mode,"signrows") || !std::strcmp(mode,"verify-signrows") || !std::strcmp(mode,"rows-full"));
        }();
        return enabled;
    }
public:
    static size_t sign_bytes(const ggml_tensor *w) {
        static const bool enabled=[] {
            auto *mode=std::getenv("QROX_GREEDY_HEAD");
            return mode && !std::strcmp(mode,"sign");
        }();
        return (enabled || row_mode()) && w->type==GGML_TYPE_Q8_0 && w->ne[0]==2048 &&
               w->ne[1]==248320 && ggml_is_matrix(w) ?
               w->ne[1]*(sizeof(qrox_sign::Bits)+sizeof(float)) : 0;
    }
    static bool gather(const ggml_tensor *w,const int32_t *ids,int n,void *out) {
        if(!ids || !out || n<=0 || w->ne[1]%16 || w->ne[0]%64) return false;
        for(int i=0;i<n;++i) if(ids[i]<0 || ids[i]>=w->ne[1]) return false;
        for(int i=0;i<n;++i) {
            auto *dst=static_cast<block_q8_0 *>(out)+i*(w->ne[0]/32);
            if(row_mode() && sign_bytes(w)) memcpy(dst,(const block_q8_0*)w->data+64*ids[i],64*sizeof(*dst));
            else if(compact(w)) read_row<2,8>(w,ids[i],dst);
            else if(paired()) read_row<2>(w,ids[i],dst);
            else read_row<1>(w,ids[i],dst);
        }
        return true;
    }
private:
    struct Input {
        int32_t qs[8], correction;
        float d;
    };
#if QROX_VNNI
    // Preserve ggml's round-to-nearest quantization and fp16 scale.
    static void encode(const float *p,Input &a,block_q8_0 *raw) {
        const auto lo=_mm512_loadu_ps(p), hi=_mm512_loadu_ps(p+16);
        const float peak=_mm512_reduce_max_ps(_mm512_max_ps(_mm512_abs_ps(lo),_mm512_abs_ps(hi)));
        const auto mul=_mm512_set1_ps(peak==0.f ? 0.f : 127.f/peak);
        constexpr int nearest=_MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC;
        const auto l=_mm512_cvt_roundps_epi32(_mm512_mul_ps(lo,mul),nearest);
        const auto h=_mm512_cvt_roundps_epi32(_mm512_mul_ps(hi,mul),nearest);
        const auto bytes=_mm256_set_m128i(_mm512_cvtsepi32_epi8(h),_mm512_cvtsepi32_epi8(l));
        _mm256_storeu_si256((__m256i*)a.qs,bytes);
        // Sum the saturated bytes, including for overflowing reciprocals.
        const auto pairs=_mm256_maddubs_epi16(_mm256_set1_epi8(1),bytes);
        a.correction=-128*_mm512_reduce_add_epi32(_mm512_cvtepi16_epi32(pairs));
        const auto d=_cvtss_sh(peak/127.f,_MM_FROUND_TO_NEAREST_INT);
        if(raw) {
            raw->d=d;
            memcpy(raw->qs,a.qs,32);
        }
        a.d=GGML_FP16_TO_FP32(d);
    }
#endif
    int repack(ggml_tensor *w,const void *data,size_t bytes) override {
        GGML_ASSERT(bytes==ggml_nbytes(w));
        if(sign_bytes(w)) {
            auto *bits=(qrox_sign::Bits*)((char*)w->data+bytes);
            auto *scale=(float*)(bits+w->ne[1]);
            auto unpack=ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float;
            for(int i=0;i<w->ne[1];++i) {
                float x[2048],sum=0;
                unpack((const block_q8_0*)data+64*i,x,2048);
                bits[i]={};
                for(int j=0;j<2048;++j) {
                    sum+=std::abs(x[j]);
                    if(x[j]>0) bits[i].b[j/64]|=uint64_t(1)<<(j%64);
                }
                scale[i]=sum/2048;
            }
            if(row_mode()) {
                memcpy(w->data,data,bytes);
                fprintf(stderr,"QROX_PACKED_Q8 %s signrows\n",w->name);
                return 0;
            }
        }
        if(compact(w)) return pack<2,8>(w,data);
        return paired() ? pack<2>(w,data) : pack<1>(w,data);
    }
    template<int B,int R=16> static int pack(ggml_tensor *w,const void *data) {
        auto *dst=(Tile<B,R>*)w->data;
        const auto *src=(const block_q8_0*)data;
        const int nb=w->ne[0]/32;
        GGML_ASSERT(nb%B==0);
        const int full=w->ne[1]/16*16;
        // HC inject has 260 rows. Keep its last four in ggml format without padding.
        if(full<w->ne[1]) memcpy((block_q8_0*)w->data+full*nb,src+full*nb,
                                (w->ne[1]-full)*w->nb[1]);
        for(int r=0;r<full;r+=R) for(int i=0;i<nb;++i) {
            auto &tile=dst[(r/R*nb+i)/B];
            for(int l=0;l<R;++l) {
                const auto &b=src[(r+l)*nb+i];
                memcpy(tile.d[i%B]+l,&b.d,2);
                for(int j=0;j<8;++j) {
                    uint32_t u;
                    memcpy(&u,b.qs+4*j,4);
                    u^=0x80808080u;
                    memcpy(tile.qs[i%B][j][l],&u,4);
                }
            }
        }
        if(B==2) fprintf(stderr,"QROX_PAIRED_Q8 %s\n",w->name);
        fprintf(stderr,"QROX_PACKED_Q8 %s\n",w->name);
        return 0;
    }
    template<int N, bool split=false,bool panel=false,bool interleave=false,int B> static void project(const Tile<B> *w,const Input *x,int nb,float *y,size_t stride,int start=0,int end=0) {
        if constexpr (!panel) {
            start=0;
            end=nb;
        }
        auto input_at=[&](int t,int i) -> const Input & {
            return x[interleave ? i*N+t : t*nb+i];
        };
        w+=start/B;
#if QROX_VNNI
        __m512 sums[N];
        for(int t=0;t<N;++t) sums[t]=start ? _mm512_loadu_ps(y+t*stride) : _mm512_setzero_ps();
        for(int base=start;base<end;base+=B,++w) {
            // Keep block offsets constant in the inner dot products.
            #if defined(__clang__)
            #pragma clang loop unroll(full)
            #elif defined(__GNUC__)
            #pragma GCC unroll 2
            #endif
            for(int lane=0;lane<B;++lane) {
                const int i=base+lane;
                __m512i acc[N];
                for(int t=0;t<N;++t) acc[t]=_mm512_set1_epi32(input_at(t,i).correction);
                if constexpr (split) {
                    // Two independent VNNI chains per column, one shared weight load.
                    __m512i other[N];
                    for(int t=0;t<N;++t) other[t]=_mm512_setzero_si512();
                    for(int j=0;j<8;j+=2) {
                        const auto even=_mm512_loadu_si512(w->qs[lane][j]);
                        const auto odd=_mm512_loadu_si512(w->qs[lane][j+1]);
                        for(int t=0;t<N;++t) {
                            const auto &input=input_at(t,i);
                            acc[t]=_mm512_dpbusd_epi32(acc[t],even,_mm512_set1_epi32(input.qs[j]));
                            other[t]=_mm512_dpbusd_epi32(other[t],odd,_mm512_set1_epi32(input.qs[j+1]));
                        }
                    }
                    for(int t=0;t<N;++t) acc[t]=_mm512_add_epi32(acc[t],other[t]);
                } else {
                    for(int j=0;j<8;++j) {
                        const auto weights=_mm512_loadu_si512(w->qs[lane][j]);
                        for(int t=0;t<N;++t) {
                            const auto in=_mm512_set1_epi32(input_at(t,i).qs[j]);
                            acc[t]=_mm512_dpbusd_epi32(acc[t],weights,in);
                        }
                    }
                }
                auto d=_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)w->d[lane]));
                for(int t=0;t<N;++t) {
                    auto factor=_mm512_mul_ps(d,_mm512_set1_ps(input_at(t,i).d));
                    sums[t]=_mm512_fmadd_ps(factor,_mm512_cvtepi32_ps(acc[t]),sums[t]);
                }
            }
        }
        for(int t=0;t<N;++t) _mm512_storeu_ps(y+t*stride,sums[t]);
#else
        for(int t=0;t<N;++t) for(int l=0;l<16;++l) {
            float sum=start ? y[t*stride+l] : 0;
            for(int i=start;i<end;++i) {
                const auto &a=input_at(t,i);
                int acc=a.correction;
                for(int j=0;j<8;++j) for(int b=0;b<4;++b)
                    acc+=int(w[(i-start)/B].qs[i%B][j][l][b])*((const int8_t*)a.qs)[4*j+b];
                sum=std::fma(qrox::fp32(w[(i-start)/B].d[i%B][l])*a.d,float(acc),sum);
            }
            y[t*stride+l]=sum;
        }
#endif
    }
#if QROX_VNNI
    // Each K block owns N independent integer sums. Load weights once per
    // block for all verification columns, then retire the FMAs in K order.
#if defined(__AVX512VL__)
    // Two workers read opposite halves of each cache line. Keep the original
    // block order for the two floating point accumulations.
    template<int B,int R> static void project_half(const Tile<B,R> *w,const Input *x,int nb,int lane,float *y) {
        auto sum=_mm256_setzero_ps();
        for(int i=0;i<nb;i+=2,w+=2/B) {
            __m256i acc[2]={_mm256_set1_epi32(x[i].correction),_mm256_set1_epi32(x[i+1].correction)};
            #if defined(__clang__)
            #pragma clang loop unroll(full)
            #elif defined(__GNUC__)
            #pragma GCC unroll 8
            #endif
            for(int j=0;j<8;++j) {
                for(int k=0;k<2;++k) {
                    auto weights=_mm256_loadu_si256((const __m256i*)w[k/B].qs[k%B][j][lane]);
                    acc[k]=_mm256_dpbusd_epi32(acc[k],weights,_mm256_set1_epi32(x[i+k].qs[j]));
                }
            }
            for(int k=0;k<2;++k) {
                auto scale=_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(w[k/B].d[k%B]+lane)));
                auto factor=_mm256_mul_ps(scale,_mm256_set1_ps(x[i+k].d));
                sum=_mm256_fmadd_ps(factor,_mm256_cvtepi32_ps(acc[k]),sum);
            }
        }
        _mm256_storeu_ps(y,sum);
    }
    // Keep one 8-row weight vector live for all six requests. Each column
    // retains the scalar path's ascending K order and independent FP32 sum.
    static void project_half_six(const Tile<2,8> *w,const Input *x,int nb,float *y,int stride) {
        __m256 sum[6]={};
        for(int i=0;i<nb;++i) {
            const auto &tile=w[i/2];
            __m256i acc[6];
            for(int c=0;c<6;++c) acc[c]=_mm256_set1_epi32(x[c*nb+i].correction);
            #if defined(__clang__)
            #pragma clang loop unroll(full)
            #elif defined(__GNUC__)
            #pragma GCC unroll 8
            #endif
            for(int j=0;j<8;++j) {
                auto weights=_mm256_loadu_si256((const __m256i*)tile.qs[i%2][j]);
                for(int c=0;c<6;++c)
                    acc[c]=_mm256_dpbusd_epi32(acc[c],weights,_mm256_set1_epi32(x[c*nb+i].qs[j]));
            }
            auto scale=_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)tile.d[i%2]));
            for(int c=0;c<6;++c) {
                auto factor=_mm256_mul_ps(scale,_mm256_set1_ps(x[c*nb+i].d));
                sum[c]=_mm256_fmadd_ps(factor,_mm256_cvtepi32_ps(acc[c]),sum[c]);
            }
        }
        for(int c=0;c<6;++c) _mm256_storeu_ps(y+c*stride,sum[c]);
    }
#endif
    template<int K,int N,int B> static void project_blocks(const Tile<B> *w,const Input *x,int nb,float *y,int stride) {
        static_assert(K%B==0);
        __m512 sum[N];
        for(int t=0;t<N;++t) sum[t]=_mm512_setzero_ps();
        for(int i=0;i<nb;i+=K,w+=K/B) {
            __m512i acc[K][N];
            #if defined(__clang__)
            #pragma clang loop unroll(full)
            #elif defined(__GNUC__)
            #pragma GCC unroll 4
            #endif
            for(int k=0;k<K;++k) {
                for(int t=0;t<N;++t) acc[k][t]=_mm512_set1_epi32(x[t*nb+i+k].correction);
                #if defined(__clang__)
                #pragma clang loop unroll(full)
                #elif defined(__GNUC__)
                #pragma GCC unroll 8
                #endif
                for(int j=0;j<8;++j) {
                    const auto weights=_mm512_loadu_si512(w[k/B].qs[k%B][j]);
                    for(int t=0;t<N;++t) {
                        const auto in=_mm512_set1_epi32(x[t*nb+i+k].qs[j]);
                        acc[k][t]=_mm512_dpbusd_epi32(acc[k][t],weights,in);
                    }
                }
            }
            for(int k=0;k<K;++k) {
                const auto scale=_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)w[k/B].d[k%B]));
                for(int t=0;t<N;++t) {
                    const auto factor=_mm512_mul_ps(scale,_mm512_set1_ps(x[t*nb+i+k].d));
                    sum[t]=_mm512_fmadd_ps(factor,_mm512_cvtepi32_ps(acc[k][t]),sum[t]);
                }
            }
        }
        for(int t=0;t<N;++t) _mm512_storeu_ps(y+t*stride,sum[t]);
    }
    // Share each activation broadcast across T tiles and keep two independent
    // K blocks per tile. Apply scales in the original order for bitwise parity.
    template<int T,int B> static void decode_tiles(const Tile<B> *w,const Input *x,
            int nb,int step,float *y) {
        const int pitch=step*(nb/B);
        __m512 sum[T];
        for(int t=0;t<T;++t) sum[t]=_mm512_setzero_ps();
        for(int i=0;i<nb;i+=2,w+=2/B) {
            __m512i acc[2][T];
            for(int k=0;k<2;++k) {
                const auto bias=_mm512_set1_epi32(x[i+k].correction);
                for(int t=0;t<T;++t) acc[k][t]=bias;
            }
            for(int j=0;j<8;++j) {
                for(int k=0;k<2;++k) {
                    const auto v=_mm512_set1_epi32(x[i+k].qs[j]);
                    for(int t=0;t<T;++t) {
                        const auto a=_mm512_loadu_si512(w[t*pitch+k/B].qs[k%B][j]);
                        acc[k][t]=_mm512_dpbusd_epi32(acc[k][t],a,v);
                    }
                }
            }
            for(int k=0;k<2;++k) {
                const auto d=_mm512_set1_ps(x[i+k].d);
                for(int t=0;t<T;++t) {
                    const auto *scale=(const __m256i*)w[t*pitch+k/B].d[k%B];
                    const auto f=_mm512_mul_ps(_mm512_cvtph_ps(_mm256_loadu_si256(scale)),d);
                    sum[t]=_mm512_fmadd_ps(f,_mm512_cvtepi32_ps(acc[k][t]),sum[t]);
                }
            }
        }
        for(int t=0;t<T;++t) _mm512_storeu_ps(y+16*t*step,sum[t]);
    }
    // Four independent dot chains. Split only exact integer sums, keeping
    // the two FP32 scale/FMA steps in their original order.
    template<int B> static void project_asm(const Tile<B> *w,const Input *x,int nb,float *y) {
        __m512 sum=_mm512_setzero_ps();
        for(int i=0;i<nb;i+=2,w+=2/B) {
            __m512i acc[2][2];
            for(int k=0;k<2;++k) {
                acc[k][0]=_mm512_set1_epi32(x[i+k].correction);
                acc[k][1]=_mm512_setzero_si512();
            }
            #if defined(__clang__)
            #pragma clang loop unroll(full)
            #elif defined(__GNUC__)
            #pragma GCC unroll 4
            #endif
            for(int j=0;j<4;++j) {
                for(int k=0;k<2;++k) for(int h=0;h<2;++h) {
                    const int p=2*j+h;
                    const auto weights=_mm512_loadu_si512(w[k/B].qs[k%B][p]);
                    const auto &q=x[i+k].qs[p];
                    #if defined(__GNUC__) && !defined(_MSC_VER)
                    __asm__("vpdpbusd {%2%{1to16%}, %1, %0|%0, %1, %2%{1to16%}}"
                            : "+v"(acc[k][h]) : "v"(weights), "m"(q));
                    #else
                    acc[k][h]=_mm512_dpbusd_epi32(acc[k][h],weights,_mm512_set1_epi32(q));
                    #endif
                }
            }
            for(int k=0;k<2;++k) {
                const auto dot=_mm512_add_epi32(acc[k][0],acc[k][1]);
                const auto scale=_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)w[k/B].d[k%B]));
                const auto factor=_mm512_mul_ps(scale,_mm512_set1_ps(x[i+k].d));
                sum=_mm512_fmadd_ps(factor,_mm512_cvtepi32_ps(dot),sum);
            }
        }
        _mm512_storeu_ps(y,sum);
    }
    // Share each input broadcast between two worker-owned tiles, and each
    // weight vector across all verification columns. Preserve block FMA order.
    template<int N,bool packed=false,bool resume=false,int ahead=0,int B> static void project_two(const Tile<B> *a,const Tile<B> *b,
            const Input *x,int nb,float *ya,float *yb,int stride,bool accumulate=false) {
        __m512 sa[N],sb[N];
        for(int t=0;t<N;++t) {
            sa[t]=resume && accumulate ? _mm512_loadu_ps(ya+t*stride) : _mm512_setzero_ps();
            sb[t]=resume && accumulate ? _mm512_loadu_ps(yb+t*stride) : _mm512_setzero_ps();
        }
        for(int base=0;base<nb;base+=B,++a,++b) {
            for(int lane=0;lane<B;++lane) {
                const Input *in=x+(base+lane)*(packed ? N : 1);
                const int pitch=packed ? 1 : nb;
                __m512i da[N],db[N];
                for(int t=0;t<N;++t) da[t]=db[t]=_mm512_set1_epi32(in[t*pitch].correction);
                for(int j=0;j<8;++j) {
                    if constexpr(ahead>0) {
                        static_assert(ahead%B==0);
                        if(base+lane+ahead<nb) {
                            _mm_prefetch((const char*)a[ahead/B].qs[lane][j],_MM_HINT_T0);
                            _mm_prefetch((const char*)b[ahead/B].qs[lane][j],_MM_HINT_T0);
                        }
                    }
                    const auto wa=_mm512_loadu_si512(a->qs[lane][j]);
                    const auto wb=_mm512_loadu_si512(b->qs[lane][j]);
                    for(int t=0;t<N;++t) {
                        const auto v=_mm512_set1_epi32(in[t*pitch].qs[j]);
                        da[t]=_mm512_dpbusd_epi32(da[t],wa,v);
                        db[t]=_mm512_dpbusd_epi32(db[t],wb,v);
                    }
                }
                const auto fa=_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)a->d[lane]));
                const auto fb=_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)b->d[lane]));
                for(int t=0;t<N;++t) {
                    const auto d=_mm512_set1_ps(in[t*pitch].d);
                    sa[t]=_mm512_fmadd_ps(_mm512_mul_ps(fa,d),_mm512_cvtepi32_ps(da[t]),sa[t]);
                    sb[t]=_mm512_fmadd_ps(_mm512_mul_ps(fb,d),_mm512_cvtepi32_ps(db[t]),sb[t]);
                }
            }
        }
        for(int t=0;t<N;++t) {
            _mm512_storeu_ps(ya+t*stride,sa[t]);
            _mm512_storeu_ps(yb+t*stride,sb[t]);
        }
    }
    // Keep all twelve FP32 sums live across K. Some GCC versions spill the
    // arrays in project_two when unrolling the eight VNNI steps.
    template<bool fused_dot=false,bool look=false,int B> static void project_registers(const Tile<B> *a,const Tile<B> *b,
            const Input *x,int nb,float *y,int stride) {
        const auto zero=_mm512_setzero_ps();
        __m512 a0=zero,a1=zero,a2=zero,a3=zero,a4=zero,a5=zero;
        __m512 b0=zero,b1=zero,b2=zero,b3=zero,b4=zero,b5=zero;
        for(int i=0;i<nb;++i,x+=6) {
            const int lane=i%B;
            const auto &u=a[i/B], &v=b[i/B];
            __m512i da[6],db[6];
            for(int t=0;t<6;++t) da[t]=db[t]=_mm512_set1_epi32(x[t].correction);
            // GCC 13 spills both dot arrays if the paired asm stays in a loop.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 8
#endif
            for(int j=0;j<8;++j) {
                if constexpr(look) {
                    static_assert(4%B==0);
                    if(i+4<nb) {
                        _mm_prefetch((const char*)a[(i+4)/B].qs[lane][j],_MM_HINT_T0);
                        _mm_prefetch((const char*)b[(i+4)/B].qs[lane][j],_MM_HINT_T0);
                    }
                }
                const auto wa=_mm512_loadu_si512(u.qs[lane][j]);
                const auto wb=_mm512_loadu_si512(v.qs[lane][j]);
                auto dot=[&](int t) {
                    const auto q=_mm512_set1_epi32(x[t].qs[j]);
#if defined(__GNUC__) && !defined(_MSC_VER)
                    if constexpr(fused_dot) {
                        // Bind the broadcast to one register across both tiles.
                        // The first destination is written before wb is read.
                        __asm__("vpdpbusd {%4, %2, %0|%0, %2, %4}\n\t"
                                "vpdpbusd {%4, %3, %1|%1, %3, %4}"
                                : "+&v"(da[t]), "+v"(db[t]) : "v"(wa), "v"(wb), "v"(q));
                        return;
                    }
#endif
                    da[t]=_mm512_dpbusd_epi32(da[t],wa,q);
                    db[t]=_mm512_dpbusd_epi32(db[t],wb,q);
                };
                if constexpr(fused_dot) {
                    dot(0); dot(1); dot(2); dot(3); dot(4); dot(5);
                } else {
                    for(int t=0;t<6;++t) dot(t);
                }
            }
            const auto fa=_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)u.d[lane]));
            const auto fb=_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)v.d[lane]));
            auto update=[&](int t,__m512 &sa,__m512 &sb) {
                const auto d=_mm512_set1_ps(x[t].d);
                sa=_mm512_fmadd_ps(_mm512_mul_ps(fa,d),_mm512_cvtepi32_ps(da[t]),sa);
                sb=_mm512_fmadd_ps(_mm512_mul_ps(fb,d),_mm512_cvtepi32_ps(db[t]),sb);
            };
            update(0,a0,b0); update(1,a1,b1); update(2,a2,b2);
            update(3,a3,b3); update(4,a4,b4); update(5,a5,b5);
        }
        auto store=[&](int t,__m512 sa,__m512 sb) {
            _mm512_storeu_ps(y+t*stride,sa);
            _mm512_storeu_ps(y+t*stride+16,sb);
        };
        store(0,a0,b0); store(1,a1,b1); store(2,a2,b2);
        store(3,a3,b3); store(4,a4,b4); store(5,a5,b5);
    }
    // Two 64x3 products share the existing interleaved group of six inputs.
    // Keep twelve dot products independent while halving scalar broadcasts.
    template<int B> static void project_quad(const Tile<B> *a,int count,
            const Input *x,int nb,float *y,int stride) {
        const auto z=_mm512_setzero_ps();
        __m512 a0=z,a1=z,a2=z,b0=z,b1=z,b2=z,c0=z,c1=z,c2=z,d0=z,d1=z,d2=z;
        for(int i=0;i<nb;++i) {
            const auto *input=x+6*i;
            const auto *w=a+i/B;
            const int lane=i%B;
            __m512i dots[4][3];
            for(int t=0;t<3;++t) {
                const auto bias=_mm512_set1_epi32(input[t].correction);
                for(int r=0;r<4;++r) dots[r][t]=bias;
            }
            for(int j=0;j<8;++j) {
                const auto q0=_mm512_set1_epi32(input[0].qs[j]);
                const auto q1=_mm512_set1_epi32(input[1].qs[j]);
                const auto q2=_mm512_set1_epi32(input[2].qs[j]);
                for(int r=0;r<4;++r) {
                    const auto v=_mm512_loadu_si512(w[r*count].qs[lane][j]);
                    dots[r][0]=_mm512_dpbusd_epi32(dots[r][0],v,q0);
                    dots[r][1]=_mm512_dpbusd_epi32(dots[r][1],v,q1);
                    dots[r][2]=_mm512_dpbusd_epi32(dots[r][2],v,q2);
                }
            }
            auto update=[&](int r,__m512 &s0,__m512 &s1,__m512 &s2) {
                const auto f=_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)w[r*count].d[lane]));
                auto add=[&](int t,__m512 &sum) {
                    const auto scale=_mm512_mul_ps(f,_mm512_set1_ps(input[t].d));
                    sum=_mm512_fmadd_ps(scale,_mm512_cvtepi32_ps(dots[r][t]),sum);
                };
                add(0,s0); add(1,s1); add(2,s2);
            };
            update(0,a0,a1,a2); update(1,b0,b1,b2);
            update(2,c0,c1,c2); update(3,d0,d1,d2);
        }
        auto store=[&](int t,__m512 u,__m512 v,__m512 w,__m512 h) {
            float *dst=y+t*stride;
            _mm512_storeu_ps(dst,u); _mm512_storeu_ps(dst+16,v);
            _mm512_storeu_ps(dst+32,w); _mm512_storeu_ps(dst+48,h);
        };
        store(0,a0,b0,c0,d0); store(1,a1,b1,c1,d1); store(2,a2,b2,c2,d2);
    }
    // Reuse 16 K blocks (17 KiB of weights) across three groups of six.
    // Store intermediate FP32 sums locally to preserve the full dot order.
    template<int B> static void panel_two(const Tile<B> *w,const Input *q,int nb,
            float *out,int rows,int blocks,int tiles,int ith,int nth) {
        constexpr int span=3, step=16;
        static_assert(step%B==0);
        const int chunks=(blocks+span-1)/span, tasks=tiles/2*chunks;
        for(int task=int(int64_t(tasks)*ith/nth);task<int(int64_t(tasks)*(ith+1)/nth);++task) {
            const int r=2*(task/chunks), first=span*(task%chunks);
            const int count=std::min(span,blocks-first);
            alignas(64) float tmp[span*6*32];
            for(int k=0;k<nb;k+=step) {
                const auto *a=w+r*(nb/B)+k/B;
                for(int g=0;g<count;++g) {
                    auto *y=tmp+g*6*32;
                    project_two<6,true,true>(a,a+nb/B,q+((first+g)*nb+k)*6,
                            std::min(step,nb-k),y,y+16,32,k!=0);
                }
            }
            for(int t=0;t<count*6;++t)
                memcpy(out+size_t(first*6+t)*rows+16*r,tmp+t*32,32*sizeof(float));
        }
    }
#endif
    // Keep one K panel of a 16-row weight tile hot while processing up to
    // four groups of eight tokens. Preserve the single-pass FMA order.
    template<int B> static void prefill(const Tile<B> *w,const Input *q,int nb,
                                        float *out,int rows,int n,int tiles,int ith,int nth) {
        const int groups=n/8;
        const int span=tiles>=nth ? 4 : 2;
        const int chunks=(groups+span-1)/span;
        const int tasks=tiles*chunks;
        for(int task=int(int64_t(tasks)*ith/nth);task<int(int64_t(tasks)*(ith+1)/nth);++task) {
            const int r=task/chunks, first=(task%chunks)*span;
            const auto *weights=w+r*(nb/B);
            alignas(64) float tmp[32*16];
            const int count=std::min(span,groups-first);
            for(int k=0;k<nb;k+=16) {
                for(int g=0;g<count;++g)
                    project<8,false,true>(weights,q+(first+g)*8*nb,nb,tmp+g*128,16,k,std::min(k+16,nb));
            }
            for(int t=0;t<count*8;++t)
                memcpy(out+size_t(first*8+t)*rows+r*16,tmp+t*16,16*sizeof(float));
        }
    }
    static int quant_mode() {
        static const int mode=[] {
            const char *v=std::getenv("QROX_Q8_PARALLEL");
            if(v && !std::strcmp(v,"private-small")) return 3;
            if(v && !std::strcmp(v,"private")) return 2;
            return int(v && !std::strcmp(v,"1"));
        }();
        return mode;
    }
    static bool six_k_ranges(int64_t n) {
        static const bool enabled=[] {
            const char *v=std::getenv("QROX_Q8_BATCH_QUANT");
            return v && !std::strcmp(v,"k6");
        }();
        return n==6 && enabled;
    }
    static bool batch_quant(int64_t n) {
        static const bool enabled=[] {
            const char *v=std::getenv("QROX_Q8_BATCH_QUANT");
            return v && !std::strcmp(v,"1");
        }();
        return (enabled && n>=2 && n<=6) || six_k_ranges(n);
    }
    // Experimental greedy head. Keep each worker's best 32 tiles by
    // partial maximum, then resume those accumulators in original K order.
    template<int B> static void screen_head(const Tile<B> *w,const Input *q,
                                           float *out,int begin,int end,int prefix) {
        constexpr int limit=32;
        int keep[limit], count=0;
        auto score=[&](int i) {
            const float *p=out+16*i;
            return *std::max_element(p,p+16);
        };
        auto higher=[&](int a,int b) { return score(a)>score(b); };
        auto drop=[&](int i) { std::fill_n(out+16*i,16,-INFINITY); };
        for(int i=begin;i<end;++i) {
            project<1,false,true>(w+i*(64/B),q,64,out+16*i,16,0,prefix);
            if(count==limit) {
                if(!higher(i,keep[0])) {
                    drop(i);
                    continue;
                }
                std::pop_heap(keep,keep+count,higher);
                drop(keep[--count]);
            }
            keep[count++]=i;
            std::push_heap(keep,keep+count,higher);
        }
        for(int j=0;j<count;++j) {
            const int i=keep[j];
            project<1,false,true>(w+i*(64/B),q,64,out+16*i,16,prefix,64);
        }
    }
    // One fixed 1/32 vocabulary group. Cache maxima so selecting candidates
    // never has to rescan the 16 logits in a tile.
    template<int B> static void cascade_head(const Tile<B> *w,const Input *q,
                                             float *out,int begin,int end) {
        struct Candidate { float peak; int tile; };
        Candidate candidates[485];
        GGML_ASSERT(end-begin==485);
        for(int j=0;j<485;++j) candidates[j].tile=begin+j;
        auto stage=[&](int count,int keep,int first,int last) {
            for(int j=0;j<count;++j) {
                const int i=candidates[j].tile;
                float *p=out+16*i;
                project<1,false,true>(w+i*(64/B),q,64,p,16,first,last);
                candidates[j].peak=*std::max_element(p,p+16);
            }
            std::nth_element(candidates,candidates+keep,candidates+count,
                [](Candidate a,Candidate b) {
                    return a.peak==b.peak ? a.tile<b.tile : a.peak>b.peak;
                });
            for(int j=keep;j<count;++j)
                std::fill_n(out+16*candidates[j].tile,16,-INFINITY);
        };
        stage(485,128,0,16);
        stage(128,32,16,26);
        for(int j=0;j<32;++j) {
            const int i=candidates[j].tile;
            project<1,false,true>(w+i*(64/B),q,64,out+16*i,16,26,64);
        }
    }
    bool work_size(int,const ggml_tensor *op,size_t &size) override {
        if(op->op!=GGML_OP_MUL_MAT) return false;
        size=sizeof(Input)*(ggml_nelements(op->src[1])/32);
        const auto n=ggml_nrows(op->src[1]);
        if(((quant_mode()==1 && n==1) || batch_quant(n)) && op->src[0]->ne[1]%16)
            size+=sizeof(block_q8_0)*(op->src[0]->ne[0]/32)*n;
        return true;
    }
    bool compute_forward(ggml_compute_params *params,ggml_tensor *op) override {
        size_t bytes;
        if(!work_size(params->nth,op,bytes)) return false;
        auto *w=op->src[0], *x=op->src[1];
        const int nb=w->ne[0]/32, rows=w->ne[1], n=ggml_nrows(x);
        GGML_ASSERT(nb<=256 && x->nb[0]==4 && op->nb[0]==4 && bytes<=params->wsize);
        auto *q=(Input*)params->wdata;
        const int nth=params->nth, ith=params->ith;
        GGML_ASSERT(ggml_is_contiguous(op));
        auto quant=ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float;
        if(row_mode() && sign_bytes(w)) {
            // Preserve Q8_0 row layout so a candidate costs one row, not a tile.
            auto dot=ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->vec_dot;
            auto *bits=(const qrox_sign::Bits*)((const char*)w->data+ggml_nbytes(w));
            auto *scale=(const float*)(bits+rows);
            const auto mode=std::getenv("QROX_GREEDY_HEAD");
            const bool screen=!std::strcmp(w->name,"output.weight") &&
                    ((n==1 && !std::strcmp(mode,"signrows")) ||
                     (n<=5 && !std::strcmp(mode,"verify-signrows")));
            auto source=[&](int c) {
                return (const float*)((const char*)x->data+(c%x->ne[1])*x->nb[1]+
                    (c/x->ne[1]%x->ne[2])*x->nb[2]+(c/x->ne[1]/x->ne[2])*x->nb[3]);
            };
            auto project_row=[&](int c,int r,const block_q8_0 *activation) {
                dot(2048,(float*)op->data+size_t(c)*rows+r,0,
                    (const block_q8_0*)w->data+64*r,0,activation,0,1);
            };
            if(!screen) {
                block_q8_0 activation[64];
                for(int c=0;c<n;++c) {
                    quant(source(c),activation,2048);
                    for(int r=rows*ith/nth;r<rows*(ith+1)/nth;++r) project_row(c,r,activation);
                }
                return true;
            }
            // One pass over the sign index for all positions in a verification batch.
            block_q8_0 activation[5][64];
            qrox_sign::Bits input[5][4]={};
            for(int c=0;c<n;++c) {
                quant(source(c),activation[c],2048);
                qrox_sign::encode(source(c),input[c]);
            }
            for(int g=ith;g<32;g+=nth) {
                constexpr int group=7760,keep=128;
                struct Candidate { float score; int row; };
                Candidate heap[5][keep];
                auto better=[](Candidate a,Candidate b) {
                    return a.score==b.score ? a.row<b.row : a.score>b.score;
                };
                for(int j=0;j<group;++j) {
                    int r=g*group+j;
                    for(int c=0;c<n;++c) {
                        auto *top=heap[c];
                        ((float*)op->data)[c*rows+r]=-INFINITY;
                        Candidate v{scale[r]*qrox_sign::dot(bits[r],input[c]),r};
                        if(j<keep) {
                            top[j]=v;
                            std::push_heap(top,top+j+1,better);
                        } else if(better(v,top[0])) {
                            std::pop_heap(top,top+keep,better);
                            top[keep-1]=v;
                            std::push_heap(top,top+keep,better);
                        }
                    }
                }
                for(int c=0;c<n;++c)
                    for(auto v:heap[c]) project_row(c,v.row,activation[c]);
            }
            return true;
        }
        static const bool narrow=[] {
            const char *v=std::getenv("QROX_Q8_WIDTH");
            return v && std::strcmp(v,"4")==0;
        }();
        const int tiles=rows/16;
        // When there are more workers than row tiles, six requests normally
        // split 4+2. Try equal work (3+3) or one weight pass on fewer cores.
        static const int short_six=[] {
            const char *v=std::getenv("QROX_Q8_SIX");
            if(v && !std::strcmp(v,"once")) return 6;
            return v && !std::strcmp(v,"even") ? 3 : 4;
        }();
        const int width=narrow ? 4 : tiles<nth && n<=8 ? (n==6 ? short_six : 4) : 8;
        static const bool panels=[] {
            const char *v=std::getenv("QROX_Q8_PANEL");
            return v && !std::strcmp(v,"1");
        }();
        static const int interleave=[] {
            const char *v=std::getenv("QROX_Q8_INTERLEAVE");
            if(v && !std::strcmp(v,"group")) return 2;
            return int(v && !std::strcmp(v,"1"));
        }();
        // Keep partial groups in column order for the existing cleanup kernels.
        const bool small=compact(w);
        static_assert(sizeof(Input)==40 && offsetof(Input,correction)==32 && offsetof(Input,d)==36);
        static const unsigned rust_batch=[] {
            const char *v=std::getenv("QROX_Q8_PACKED_BATCH");
            if(!v || !qrox_head16_available()) return 0u;
            if(!std::strcmp(v,"1")) v="78";
            unsigned mask=0;
            for(;*v;++v) {
                if(*v<'2' || *v>'8') return 0u;
                mask|=1u<<(*v-'0');
            }
            return mask;
        }();
        // For partial tiles the column owner runs ggml's row tail before
        // the barrier. Leave shared tails to the original task scheduler.
        const bool packed_batch=rust_batch && n>=2 && n<=8 && (rust_batch & (1u<<n)) &&
                                width==8 && !small &&
                                !paired() && !panels && tiles>0 && nb>0 &&
                                (rows%16==0 || !batch_quant(n));
        const int packed_cols=packed_batch ? n : !small && interleave && width==8 && !panels ? n/8*8 : 0;
#if QROX_VNNI
        static const int prefill_dual=[] {
            const char *v=std::getenv("QROX_Q8_PREFILL_DUAL");
            if(v && !std::strcmp(v,"dotpair")) return 7;
            if(v && !std::strcmp(v,"quad256")) return 6;
            if(v && !std::strcmp(v,"quad")) return 5;
            if(v && !std::strcmp(v,"registers")) return 4;
            if(v && !std::strcmp(v,"panel")) return 3;
            if(v && !std::strcmp(v,"packed")) return 2;
            return int(v && !std::strcmp(v,"1"));
        }();
        static const int six=[] {
            const char *v=std::getenv("QROX_Q8_SIX_DUAL");
            if(v && !strcmp(v,"dotpair")) return 2;
            return int(v && !strcmp(v,"1"));
        }();
        const bool use_dual=!small && ((prefill_dual && n>=16) || (six && n==6 && tiles>=2*nth))
                && !panels && !packed_cols && width==8 && tiles%2==0;
        const int packed6=use_dual && (n==6 || prefill_dual>=2) ? n/6*6 : 0;
#else
        constexpr int packed6=0;
#endif
        // At B=1 each worker can encode the same input independently. Never
        // skip the barrier for shared inputs, even on workers with no row tiles.
        const int mode=n==1 && nth>1 ? quant_mode() : 0;
        // Give a worker the same K interval in all six columns. Adjacent
        // packed Input records then have a single writer except at boundaries.
        const bool k6=six_k_ranges(n);
        const bool batch=batch_quant(n) && !k6;
        const bool parallel=mode==1 || batch || k6;
        const bool independent=mode==2 || (mode==3 && ggml_nelements(w)<=8388608);
        alignas(64) Input private_q[256];
        if(independent) q=private_q;
        const int tail=parallel ? rows%16 : 0;
        // Tail rows use the original ggml dot product, so retain their full input.
        auto *shared=tail ? (block_q8_0*)(q+nb*n) : nullptr;
        // Divide the flattened column/block range, including partial columns.
        const int count=batch ? nb*n : nb;
        const int begin_q=parallel ? count*ith/nth : 0;
        const int end_q=parallel ? count*(ith+1)/nth : nb;
        // Neighboring interleaved columns share cache lines. Assign adjacent
        // columns together without dropping threads for short prompts.
        const bool group=!k6 && (packed6 || (packed_cols && interleave==2));
        const int first_col=batch ? begin_q/nb : group ? int(int64_t(n)*ith/nth) : ((parallel || independent) ? 0 : ith);
        const int end_col=batch ? (end_q+nb-1)/nb : group ? int(int64_t(n)*(ith+1)/nth) : n;
        for(int col=first_col;col<end_col;col+=(batch || group || k6) ? 1 : nth) {
            const int lo=batch ? std::max(0,begin_q-col*nb) : begin_q;
            const int hi=batch ? std::min(nb,end_q-col*nb) : end_q;
            if(lo>=hi) continue;
            auto *p=(char*)x->data+(col%x->ne[1])*x->nb[1]+
                (col/x->ne[1]%x->ne[2])*x->nb[2]+(col/x->ne[1]/x->ne[2])*x->nb[3];
#if QROX_VNNI
            static const bool fused=[] {
                const char *v=std::getenv("QROX_Q8_FUSED");
                return v && !std::strcmp(v,"1");
            }();
#endif
            block_q8_0 local[256];
            auto *tmp=tail ? shared+col*nb : local;
            auto input=[&](int i) -> Input & {
                // Store one 6-column block together. The remainder is column-major.
                if(packed_batch) return q[i*n+col];
                if(col<packed6) return q[(col/6*nb+i)*6+col%6];
                return q[col<packed_cols ? (col/8*nb+i)*8+col%8 : col*nb+i];
            };
#if QROX_VNNI
            if(fused) {
                for(int i=lo;i<hi;++i)
                    encode((const float*)p+32*i,input(i),rows%16 ? tmp+i : nullptr);
            } else
#endif
            {
                quant((float*)p+lo*32,tmp+lo,(hi-lo)*32);
                for(int i=lo;i<hi;++i) {
                    auto &a=input(i);
                    a.d=GGML_FP16_TO_FP32(tmp[i].d);
                    memcpy(a.qs,tmp[i].qs,32);
                    int sum=0;
                    for(int j=0;j<32;++j) sum+=tmp[i].qs[j];
                    a.correction=-128*sum;
                }
            }
            if(!parallel && rows%16 && (!independent || ith==0)) {
                auto dot=ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->vec_dot;
                for(int r=rows/16*16;r<rows;++r)
                    dot(nb*32,(float*)op->data+col*rows+r,0,
                        (const block_q8_0*)w->data+r*nb,0,tmp,0,1);
            }
        }
        if(!independent) ggml_barrier(params->threadpool);
        if(packed_batch) {
            if(!ith) switch(n) {
                case 2: announce_batch<2>(); break;
                case 3: announce_batch<3>(); break;
                case 4: announce_batch<4>(); break;
                case 5: announce_batch<5>(); break;
                case 6: announce_batch<6>(); break;
                case 7: announce_batch<7>(); break;
                case 8: announce_batch<8>(); break;
            }
            const int first=tiles*ith/nth, last=tiles*(ith+1)/nth;
            if(last>first) qrox_packed_batch((const Tile<1>*)w->data+first*nb,q,
                    (float*)op->data+16*first,last-first,rows,nb,n);
            return true;
        }
        if(n==1 && nb==64 && rows==248320 && !std::strcmp(w->name,"output.weight")) {
            const char *mode=std::getenv("QROX_GREEDY_HEAD");
            if(sign_bytes(w)) {
                auto *bits=(const qrox_sign::Bits*)((const char*)w->data+ggml_nbytes(w));
                auto *scale=(const float*)(bits+rows);
                auto *out=(float*)op->data;
                qrox_sign::Bits input[4]={};
                qrox_sign::encode((const float*)x->data,input);
                // 32 disjoint vocabulary groups, independent of thread count.
                for(int g=ith;g<32;g+=nth) {
                    constexpr int group=485,keep=48;
                    float peaks[group];
                    int order[group];
                    for(int i=0;i<group;++i) {
                        const int r=(g*group+i)*16;
                        float peak=-INFINITY;
                        for(int j=r;j<r+16;++j) {
                            peak=std::max(peak,scale[j]*qrox_sign::dot(bits[j],input));
                            out[j]=-INFINITY;
                        }
                        peaks[i]=peak;
                        order[i]=i;
                    }
                    std::nth_element(order,order+keep,order+group,[&](int a,int b) {
                        return peaks[a]==peaks[b] ? a<b : peaks[a]>peaks[b];
                    });
                    for(int j=0;j<keep;++j) {
                        const int i=g*group+order[j];
                        if(paired()) project<1>((const Tile<2>*)w->data+i*32,q,64,out+16*i,16);
                        else project<1>((const Tile<1>*)w->data+i*64,q,64,out+16*i,16);
                    }
                }
                return true;
            }
            // Prefix in 32-channel blocks, aligned to both tile formats.
            const int prefix=!mode ? 0 :
                !std::strcmp(mode,"half") ? 32 :
                !std::strcmp(mode,"896") ? 28 :
                !std::strcmp(mode,"832") ? 26 :
                !std::strcmp(mode,"768") ? 24 :
                !std::strcmp(mode,"cascade") ? 16 : 0;
            if(prefix) {
                // Match c7a.8xlarge candidate groups even on smaller hosts.
                // Keep the original half mode's per-worker policy.
                const int groups=prefix==32 ? nth : 32;
                for(int g=ith;g<groups;g+=nth) {
                    const int begin=tiles*g/groups,end=tiles*(g+1)/groups;
                    if(prefix==16) {
                        if(paired()) cascade_head((const Tile<2>*)w->data,q,(float*)op->data,begin,end);
                        else cascade_head((const Tile<1>*)w->data,q,(float*)op->data,begin,end);
                    } else if(paired()) screen_head((const Tile<2>*)w->data,q,(float*)op->data,begin,end,prefix);
                    else screen_head((const Tile<1>*)w->data,q,(float*)op->data,begin,end,prefix);
                }
                return true;
            }
        }
#if QROX_VNNI && defined(__AVX512VL__)
        static const bool half=[] {
            const char *v=std::getenv("QROX_Q8_HALF");
            return v && !std::strcmp(v,"1");
        }();
        if(small || (half && n==1 && tiles && tiles*2<=nth && nb%2==0)) {
            auto *out=(float*)op->data;
            if(!ith && std::getenv("QROX_HALF_TRACE")) fprintf(stderr,"half rows=%d workers=%d\n",rows,nth);
            static const bool compact6=[] {
                const char *v=std::getenv("QROX_Q8_HALF");
                return v && !std::strcmp(v,"compact6");
            }();
            const int groups=small && compact6 ? n/6 : 0;
            if(groups && !ith && std::getenv("QROX_HALF_TRACE"))
                fprintf(stderr,"compact6 rows=%d groups=%d workers=%d\n",rows,groups,nth);
            for(int task=ith;task<tiles*2*groups;task+=nth) {
                const int h=task/groups, col=6*(task%groups);
                project_half_six((const Tile<2,8>*)w->data+h*(nb/2),q+col*nb,nb,out+col*rows+h*8,rows);
            }
            const int rem=n-6*groups;
            for(int task=ith;task<tiles*2*rem;task+=nth) {
                const int h=task/rem, col=6*groups+task%rem;
                auto *y=out+col*rows+h*8;
                auto *in=q+col*nb;
                const int lane=(h%2)*8, start=(h/2)*nb;
                if(small) project_half((const Tile<2,8>*)w->data+h*(nb/2),in,nb,0,y);
                else if(paired()) project_half((const Tile<2>*)w->data+start/2,in,nb,lane,y);
                else project_half((const Tile<1>*)w->data+start,in,nb,lane,y);
            }
            for(int j=ith;j<tail*n;j+=nth) {
                const int row=tiles*16+j%tail, col=j/tail;
                auto dot=ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->vec_dot;
                dot(nb*32,out+col*rows+row,0,(const block_q8_0*)w->data+row*nb,0,shared+col*nb,0,1);
            }
            return true;
        }
#endif
        // Avoid rereading each weight tile for the last two requests of a six-way batch.
        int offset=0;
#if QROX_VNNI
        // A 32 x 6 tile shares the input broadcasts across two 16-row tiles.
        // Each task owns both output ranges. Leave incomplete columns to the
        // original dispatch, including the independent row-tail work below.
        if(use_dual) {
            const int blocks=n/6;
            const int tasks=tiles/2*blocks;
            auto run=[&](const auto *weights,int count) {
                const bool quad=prefill_dual==5 || (prefill_dual==6 && nb==8 && rows==8192);
                if(quad && n>=16 && tiles%4==0) {
                    for(int task=int(int64_t(tasks)*ith/nth);task<int(int64_t(tasks)*(ith+1)/nth);++task) {
                        const int r=4*(task/(2*blocks)), col=6*((task/2)%blocks), half=3*(task%2);
                        auto *y=(float*)op->data+size_t(col+half)*rows+16*r;
                        project_quad(weights+r*count,count,q+col*nb+half,nb,y,rows);
                    }
                    return;
                }
                // Traverse a bounded window of activations across output rows.
                // Preserve the worker's task count even for short final windows.
                static const bool l2=[] {
                    const char *v=std::getenv("QROX_Q8_L2");
                    return v && !std::strcmp(v,"1");
                }();
                const int window=std::max(1,int((384u<<10)/(6*nb*sizeof(Input))));
                if(l2 && prefill_dual==4 && blocks>window) {
                    if(!ith && std::getenv("QROX_TRACE"))
                        fprintf(stderr,"QROX_Q8_WINDOW %d %d %d %d\n",nb*32,rows,n,window*6);
                    const int pairs=tiles/2;
                    const int end=int(int64_t(tasks)*(ith+1)/nth);
                    for(int task=int(int64_t(tasks)*ith/nth);task<end;) {
                        const int first=task/pairs/window*window;
                        const int span=std::min(window,blocks-first);
                        const int local=task-first*pairs;
                        const int r=2*(local/span), j=local%span;
                        const auto *a=weights+r*count;
                        const int take=std::min(end-task,span-j);
                        for(int i=0;i<take;++i) {
                            const int col=6*(first+j+i);
                            auto *y=(float*)op->data+size_t(col)*rows+16*r;
                            project_registers(a,a+count,q+col*nb,nb,y,rows);
                        }
                        task+=take;
                    }
                    return;
                }
                if(prefill_dual==3 && nb>16 && blocks>=3) {
                    panel_two(weights,q,nb,(float*)op->data,rows,blocks,tiles,ith,nth);
                    return;
                }
                for(int task=int(int64_t(tasks)*ith/nth);task<int(int64_t(tasks)*(ith+1)/nth);++task) {
                    const int r=2*(task/blocks), col=6*(task%blocks);
                    const auto *a=weights+r*count;
                    auto *y=(float*)op->data+size_t(col)*rows+16*r;
                    // Prefetch helps six concurrent columns but slows long prompts.
                    if(n==6 && six==2) project_registers<true,true>(a,a+count,q+col*nb,nb,y,rows);
                    else if(n==6) project_two<6,true,false,4>(a,a+count,q+col*nb,nb,y,y+16,rows);
                    else if(prefill_dual==7) project_registers<true>(a,a+count,q+col*nb,nb,y,rows);
                    else if(prefill_dual>=4) project_registers(a,a+count,q+col*nb,nb,y,rows);
                    else if(packed6) project_two<6,true>(a,a+count,q+col*nb,nb,y,y+16,rows);
                    else project_two<6>(a,a+count,q+col*nb,nb,y,y+16,rows);
                }
            };
            if(paired()) run((const Tile<2>*)w->data,nb/2);
            else run((const Tile<1>*)w->data,nb);
            offset=6*blocks;
            if(offset==n && !tail) return true;
        }
#endif
        if(panels && width==8 && n>=16 && nb>16) {
            auto *dst=(float*)op->data;
            if(paired()) prefill((const Tile<2>*)w->data,q,nb,dst,rows,n,tiles,ith,nth);
            else prefill((const Tile<1>*)w->data,q,nb,dst,rows,n,tiles,ith,nth);
            offset=n/8*8;
            if(offset==n) return true;
        }
        const int groups=(n-offset+width-1)/width;
        static const bool contiguous=[] {
            const char *v=std::getenv("QROX_CONTIGUOUS");
            return v && std::strcmp(v,"1")==0;
        }();
        static const bool split=[] {
            const char *v=std::getenv("QROX_SPLIT");
            return v && std::strcmp(v,"1")==0;
        }();
        static const bool verify_split=[] {
            const char *v=std::getenv("QROX_Q8_VERIFY_SPLIT");
            return v && !std::strcmp(v,"1");
        }();
        const int total=tiles*groups+tail*n;
        const int begin=contiguous ? int(int64_t(total)*ith/nth) : ith;
        const int end=contiguous ? int(int64_t(total)*(ith+1)/nth) : total;
        const int step=contiguous ? 1 : nth;
        int tile=begin;
#if QROX_VNNI
        static const int dual=[] {
            const char *v=std::getenv("QROX_Q8_DUAL");
            if(v && !std::strcmp(v,"small")) return 2;
            return v && !std::strcmp(v,"1") ? 1 : 0;
        }();
        static const bool verify_dual=[] {
            const char *v=std::getenv("QROX_Q8_VERIFY_DUAL");
            return v && !std::strcmp(v,"1");
        }();
        static const int verify_blocks=[] {
            const char *v=std::getenv("QROX_Q8_VERIFY_BLOCKS");
            if(v && !std::strcmp(v,"two")) return 2;
            return v && !std::strcmp(v,"1") ? 5 : 0;
        }();
        const bool two_blocks=verify_blocks && !verify_split && !verify_dual &&
                              n>=2 && n<=verify_blocks && groups==1 && nb%2==0;
        static const bool four=[] {
            const char *v=std::getenv("QROX_Q8_FOUR");
            return v && !std::strcmp(v,"1");
        }();
        static const bool decode_blocks=[] {
            const char *v=std::getenv("QROX_Q8_DECODE_BLOCKS");
            return v && !std::strcmp(v,"1");
        }();
        static const bool decode_asm=[] {
            const char *v=std::getenv("QROX_Q8_DECODE_ASM");
            return v && !std::strcmp(v,"1");
        }();
        static const int decode_group=[] {
            const char *v=std::getenv("QROX_Q8_DECODE_TILES");
            return v && !std::strcmp(v,"4") ? 4 : v && !std::strcmp(v,"2") ? 2 : 0;
        }();
        if(decode_group && decode_blocks && !split && !dual && !four && !decode_asm &&
                n==1 && nb%2==0) {
            for(;tile+(decode_group-1)*step<std::min(end,tiles);tile+=decode_group*step) {
                auto *y=(float*)op->data+16*tile;
                auto run=[&](const auto *a) {
                    if(decode_group==4) decode_tiles<4>(a,q,nb,step,y);
                    else decode_tiles<2>(a,q,nb,step,y);
                };
                if(paired()) run((const Tile<2>*)w->data+tile*(nb/2));
                else run((const Tile<1>*)w->data+tile*nb);
            }
        }
        const bool decode_pair=dual && !split && n==1 && (dual==1 || ggml_nelements(w)<=8388608);
        const bool verify_pair=verify_dual && !verify_split && n>=2 && n<=5 && groups==1;
        if(decode_pair || verify_pair) {
            for(;tile+step<std::min(end,tiles);tile+=2*step) {
                auto *y=(float*)op->data+16*tile;
                auto dispatch_two=[&](const auto *a,int count) {
                    const auto *b=a+step*count;
                    auto *z=y+16*step;
                    switch(n) {
                        case 1: project_two<1>(a,b,q,nb,y,z,rows); break;
                        case 2: project_two<2>(a,b,q,nb,y,z,rows); break;
                        case 3: project_two<3>(a,b,q,nb,y,z,rows); break;
                        case 4: project_two<4>(a,b,q,nb,y,z,rows); break;
                        case 5: project_two<5>(a,b,q,nb,y,z,rows); break;
                    }
                };
                if(paired()) dispatch_two((const Tile<2>*)w->data+tile*(nb/2),nb/2);
                else dispatch_two((const Tile<1>*)w->data+tile*nb,nb);
            }
        }
#endif
        for(;tile<end;tile+=step) {
            if(tail && tile>=tiles*groups) {
                const int task=tile-tiles*groups;
                const int row=tiles*16+task%tail, col=task/tail;
                auto dot=ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->vec_dot;
                dot(nb*32,(float*)op->data+col*rows+row,0,
                    (const block_q8_0*)w->data+row*nb,0,shared+col*nb,0,1);
                continue;
            }
            int r=tile/groups, col=offset+width*(tile%groups);
            auto *in=q+col*nb;
            auto *out=(float*)op->data+col*rows+r*16;
            auto dispatch=[&](const auto *a) {
#if QROX_VNNI
                if(two_blocks) {
                    switch(n) {
                        case 2: return project_blocks<2,2>(a,in,nb,out,rows);
                        case 3: return project_blocks<2,3>(a,in,nb,out,rows);
                        case 4: return project_blocks<2,4>(a,in,nb,out,rows);
                        case 5: return project_blocks<2,5>(a,in,nb,out,rows);
                    }
                }
#endif
                switch(std::min(width,n-col)) {
                    case 1:
#if QROX_VNNI
                        if(!split && !dual && n==1) {
                            if(four && nb%4==0) return project_blocks<4,1>(a,in,nb,out,rows);
                            if(decode_blocks && !four && nb%2==0) {
                                if(decode_asm) return project_asm(a,in,nb,out);
                                return project_blocks<2,1>(a,in,nb,out,rows);
                            }
                        }
#endif
                        if(split) project<1,true>(a,in,nb,out,rows);
                        else project<1>(a,in,nb,out,rows);
                        break;
                    case 2:
                        if(verify_split && n<=4) project<2,true>(a,in,nb,out,rows);
                        else project<2>(a,in,nb,out,rows);
                        break;
                    case 3:
                        if(verify_split && n<=4) project<3,true>(a,in,nb,out,rows);
                        else project<3>(a,in,nb,out,rows);
                        break;
                    case 4:
                        if(verify_split && n<=4) project<4,true>(a,in,nb,out,rows);
                        else project<4>(a,in,nb,out,rows);
                        break;
                    case 5:project<5>(a,in,nb,out,rows);break;
                    case 6:project<6>(a,in,nb,out,rows);break;
                    case 7:project<7>(a,in,nb,out,rows);break;
                    case 8:
                        if(col<packed_cols) project<8,false,false,true>(a,in,nb,out,rows);
                        else project<8>(a,in,nb,out,rows);
                        break;
                }
            };
            if(paired()) dispatch((const Tile<2>*)w->data+r*(nb/2));
            else dispatch((const Tile<1>*)w->data+r*nb);
        }
        return true;
    }
};
