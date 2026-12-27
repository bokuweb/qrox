#include "tiled/tiled.h"
// Group routed inputs by expert. Each worker owns an even, disjoint range
// of rows and reuses each packed pair for up to eight tokens.
class qrox_traits final : public tensor_traits_base {
    static int native_mode(const ggml_tensor *w) {
        auto read=[](const char *key) {
            const char *v=std::getenv(key);
            if(v && std::strcmp(v,"stock")==0) return 2;
            return v && std::strcmp(v,"1")==0 ? 1 : 0;
        };
        static const int q5=read("QROX_NATIVE5"), q6=read("QROX_NATIVE6_GATE");
        static const int four=read("QROX_NATIVE4");
        if(w->type==GGML_TYPE_Q4_K || w->type==GGML_TYPE_IQ4_XS) return four;
        if(w->type==GGML_TYPE_Q5_K) return q5;
        return w->type==GGML_TYPE_Q6_K && w->ne[0]==2048 ? q6 : 0;
    }
    static bool dynamic_rows(const ggml_tensor *op) {
        static const int mode=[] {
            const char *v=std::getenv("QROX_DYNAMIC");
            if (v && std::strcmp(v,"decode")==0) return 2;
            return v && std::strcmp(v,"1")==0 ? 1 : 0;
        }();
        return mode==1 || (mode==2 && op->src[2]->ne[1]==1);
    }
    int repack(ggml_tensor *w,const void *data,size_t bytes) override {
        GGML_ASSERT(bytes==ggml_nbytes(w));
        if(native_mode(w)) {
            std::memmove(w->data,data,bytes);
            fprintf(stderr,"QROX_NATIVE_%s %s\n",w->type==GGML_TYPE_Q6_K ? "Q6" :
                    w->type==GGML_TYPE_Q5_K ? "Q5" : w->type==GGML_TYPE_Q4_K ? "Q4" : "IQ4",w->name);
        }
        else if(w->type==GGML_TYPE_IQ4_XS)
            qrox::pack((qrox::PairIQ*)w->data,(const block_iq4_xs*)data,w->ne[1]*256,w->ne[0]/256);
        else if(w->type==GGML_TYPE_Q4_K)
            qrox::pack((qrox::Pair4*)w->data,(const block_q4_K*)data,w->ne[1]*256,w->ne[0]/256);
        else if(w->type==GGML_TYPE_Q6_K)
            qrox::pack((qrox::Pair6*)w->data,(const block_q6_K*)data,w->ne[1]*256,w->ne[0]/256);
        else qrox::pack((qrox::Pair*)w->data,(const block_q5_K*)data,w->ne[1]*256,w->ne[0]/256);
        if(w->type==GGML_TYPE_IQ4_XS) fprintf(stderr,"QROX_PACKED_IQ4 %s\n",w->name);
        else fprintf(stderr,"QROX_PACKED_Q%d %s\n", w->type==GGML_TYPE_Q4_K ? 4 : w->type==GGML_TYPE_Q6_K ? 6 : 5,w->name);
        return 0;
    }
    // Expose a local view without mutating shared tensor headers. Paired
    // weights require the dedicated qrox_tiled_pairs entry point.
    struct TileView {
        ggml_tensor weight, dst;
        explicit TileView(const ggml_tensor *op):weight(*op->src[0]),dst(*op) {
            weight.extra=nullptr;
            dst.src[0]=&weight;
        }
    };
    enum class Tiling { none, hybrid, pairs, tiles6, tail4, down6, skew, hot, wide };
    static Tiling tiling() {
        static const Tiling mode=[] {
            const char *v=std::getenv("QROX_EXPERT_WIDTH");
            if(v && !std::strcmp(v,"hybrid")) return Tiling::hybrid;
            if(v && !std::strcmp(v,"pairs")) return Tiling::pairs;
            if(v && !std::strcmp(v,"tail4")) return Tiling::tail4;
            if(v && !std::strcmp(v,"tiles6")) return Tiling::tiles6;
            if(v && !std::strcmp(v,"skew")) return Tiling::skew;
            if(v && !std::strcmp(v,"down6")) return Tiling::down6;
            if(v && !std::strcmp(v,"hot")) return Tiling::hot;
            if(v && !std::strcmp(v,"wide")) return Tiling::wide;
            return Tiling::none;
        }();
        return mode;
    }
    static int tile_threshold(const ggml_tensor *w) {
        const auto mode=tiling();
        if(mode==Tiling::wide) {
            static const int minimum=[] {
                const char *v=std::getenv("QROX_TILE_MIN");
                return v && !std::strcmp(v,"16") ? 16 : 32;
            }();
            return minimum;
        }
        if(mode==Tiling::hot) return 32;
        if(mode==Tiling::none) return 0;
        if(w->type==GGML_TYPE_Q6_K) {
            if(mode==Tiling::tiles6 || mode==Tiling::tail4) return 12;
            if(mode==Tiling::skew) return w->ne[0]==512 ? 32 : 64;
            // At 16 hits per expert both projections regressed. At 32 only down won.
            return mode==Tiling::down6 && w->ne[0]==512 ? 24 : 0;
        }
        const bool paired=mode==Tiling::pairs && (w->type==GGML_TYPE_IQ4_XS || w->type==GGML_TYPE_Q4_K);
        return paired || native_mode(w) ? 12 : 0;
    }
    static size_t tiled_size(int nth,const ggml_tensor *op) {
        if(!tile_threshold(op->src[0]) || op->src[2]->ne[1]<=8 || dynamic_rows(op)) return 0;
        if((tiling()==Tiling::hot || tiling()==Tiling::wide) && op->src[2]->ne[1]<256) return 0;
        TileView view(op);
        return ggml_tiled_wdata_size(nth,&view.dst);
    }
    static int team_strip(int nth,const ggml_tensor *w) {
        if(nth!=32 || tiling()!=Tiling::wide || native_mode(w)) return 0;
        static const bool enabled=[] {
            auto *v=std::getenv("QROX_TILE_TEAMS");
            return v && !std::strcmp(v,"1");
        }();
        if(!enabled) return 0;
        return w->ne[1]==512 ? 64 : w->ne[1]==2048 ? 128 : 0;
    }
    // Assign largest Experts first. One team owns a complete projection,
    // one strip per worker. Leave the original Expert traversal order intact.
    static void assign_teams(const int32_t *start,int32_t *team,int teams,int minimum) {
        int load[4]={}, order[256], count=0;
        for(int e=0;e<256;++e) if(start[e+1]-start[e]>=minimum) order[count++]=e;
        auto cost=[&](int e) { return (start[e+1]-start[e]+15)/16; };
        std::sort(order,order+count,[&](int a,int b) {
            return cost(a)!=cost(b) ? cost(a)>cost(b) : a<b;
        });
        for(int i=0;i<count;++i) {
            const int e=order[i];
            const int t=int(std::min_element(load,load+teams)-load);
            team[e]=t;
            load[t]+=cost(e);
        }
    }
    static int sparse_routes(const ggml_tensor *ids) {
        static const int mode=[] {
            const char *v=std::getenv("QROX_SPARSE_DISPATCH");
            if(v && !std::strcmp(v,"bits")) return 2;
            return int(v && !std::strcmp(v,"1"));
        }();
        return ggml_nelements(ids)<=48 ? mode : 0;
    }
    bool work_size(int nth,const ggml_tensor *op,size_t &size) override {
        if(op->op!=GGML_OP_MUL_MAT_ID) return false;
        size=ggml_row_size(GGML_TYPE_Q8_K,ggml_nelements(op->src[1]))+
             (257+ggml_nelements(op->src[2])+((dynamic_rows(op)||sparse_routes(op->src[2]))?1+ggml_nelements(op->src[2]):0))*sizeof(int32_t);
        const size_t scratch=tiled_size(nth,op);
        if(scratch && team_strip(nth,op->src[0])) size+=256*sizeof(int32_t);
        if(scratch) size+=scratch+2*ggml_nelements(op->src[2])*sizeof(int32_t);
        return true;
    }
    bool compute_forward(ggml_compute_params *params,ggml_tensor *op) override {
        if(op->op!=GGML_OP_MUL_MAT_ID) return false;
        const auto *w=op->src[0], *x=op->src[1], *ids=op->src[2];
        int k=w->ne[0], nb=k/256, rows=w->ne[1], streams=x->ne[1], used=ids->ne[0];
        int ith=params->ith, nth=params->nth;
        size_t size;
        GGML_ASSERT(work_size(nth,op,size) && size<=params->wsize);
        GGML_ASSERT(x->type==GGML_TYPE_F32 && x->nb[0]==4 && op->type==GGML_TYPE_F32);
        auto *q=(block_q8_K*)params->wdata;
        auto *start=(int32_t*)(q+ggml_nelements(x)/256);
        auto *slots=start+257;
        auto *groups=slots+ggml_nelements(ids);
        const bool tiled=tiled_size(nth,op)>0;
        // When using tiled scratch, dynamic scheduling is disabled and groups
        // instead stores ggml's (slot, token) pairs in expert order.
        char *scratch=nullptr;
        const int strip_size=tiled ? team_strip(nth,w) : 0;
        auto *team=tiled ? groups+2*ggml_nelements(ids) : nullptr;
        if(tiled) scratch=(char*)((uintptr_t(team+(strip_size ? 256 : 0))+63)&~uintptr_t(63));
        // Combine more requests for the same expert during prefill only.
        static const int prefill_width=[] {
            const char *v=std::getenv("QROX_EXPERT_WIDTH");
            if((tiling()==Tiling::hot || tiling()==Tiling::wide)) return 0;
            if(tiling()!=Tiling::none) return -1;
            if(v && !std::strcmp(v,"auto")) return 0;
            if(v && !std::strcmp(v,"8")) return 8;
            if(v && !std::strcmp(v,"6")) return 6;
            return 4;
        }();
        // A fifth or sixth request can share the unpacked rows of a popular Expert.
        static const bool share_six=[] {
            const char *v=std::getenv("QROX_SHARE_SIX");
            return v && !std::strcmp(v,"1");
        }();
        int width=share_six && ids->ne[1]>=5 && ids->ne[1]<=6 ? 6 : 4;
        if(ids->ne[1]>8) {
            if(prefill_width>0) width=prefill_width;
            else if(w->type==GGML_TYPE_Q6_K) width=k==2048 || prefill_width<0 ? 4 : 6;
            else width=w->type==GGML_TYPE_Q4_K ? 6 : 8;
        }
        auto output=[&](int s) {return (float*)((char*)op->data+(s/used)*op->nb[2]+(s%used)*op->nb[1]);};
        auto expert=[&](int s) {
            int32_t id;
            memcpy(&id,(char*)ids->data+(s/used)*ids->nb[1]+(s%used)*ids->nb[0],4);
            GGML_ASSERT(id>=-1 && id<256);
            return id;
        };
        static const bool direct_decode=[] {
            const auto *v=std::getenv("QROX_DIRECT_DECODE");
            return v && !std::strcmp(v,"1");
        }();
        const bool direct=direct_decode && ids->ne[1]==1 && used==8 &&
                          (streams==1 || streams==8) && !dynamic_rows(op) && !tiled;
        if(ith==0 && k==512 && used==8)
            qrox_routes(ids->data,ids->nb[0],ids->nb[1],ids->ne[1],w->name);
        static const bool cluster_six=[] {
            const char *v=std::getenv("QROX_CLUSTER_SIX");
            return v && !std::strcmp(v,"1");
        }();
        const bool sparse=sparse_routes(ids) && !direct && !cluster_six && !tiled && !dynamic_rows(op);
        static const bool active_enabled=[] {
            const char *v=std::getenv("QROX_ACTIVE_ROWS");
            return v && !std::strcmp(v,"1");
        }();
        const bool active_rows=active_enabled && !sparse && ids->ne[1]>=16 && used==8 &&
                               (streams==1 || streams==used) && nth>1;
        if(sparse && ith==0 && sparse_routes(ids)==2) {
            // Two levels of masks enumerate (expert, slot) in ascending order.
            // Only initialize a slot mask on the first visit to its expert.
            uint64_t present[4]={}, routes[256];
            for(int s=0;s<ggml_nelements(ids);++s) {
                const int e=expert(s);
                if(e<0) {
                    memset(output(s),0,rows*sizeof(float));
                    continue;
                }
                auto &word=present[e>>6];
                const uint64_t bit=uint64_t(1)<<(e&63);
                if(!(word&bit)) routes[e]=0;
                word|=bit;
                routes[e]|=uint64_t(1)<<s;
            }
            int count=0, active=0;
            for(int j=0;j<4;++j) {
                for(auto mask=present[j];mask;mask&=mask-1) {
                    const int e=j*64+__builtin_ctzll(mask);
                    groups[++active]=e;
                    start[e]=count;
                    for(auto bits=routes[e];bits;bits&=bits-1)
                        slots[count++]=__builtin_ctzll(bits);
                    start[e+1]=count;
                }
            }
            groups[0]=active;
        } else if(sparse && ith==0) {
            // Sort by Expert then slot, preserving the dense scatter's order.
            int count=0, active=0;
            for(int s=0;s<ggml_nelements(ids);++s) {
                const int e=expert(s);
                if(e<0) memset(output(s),0,rows*sizeof(float));
                else slots[count++]=(e<<8)|s;
            }
            std::sort(slots,slots+count);
            for(int i=0;i<count;) {
                const int e=slots[i]>>8;
                groups[++active]=e;
                start[e]=i;
                do { slots[i++]&=255; } while(i<count && (slots[i]>>8)==e);
                start[e+1]=i;
            }
            groups[0]=active;
        } else if(!direct && ith==0) {
            memset(start,0,257*sizeof(int32_t));
            for(int s=0;s<ggml_nelements(ids);++s) {
                int e=expert(s);
                if(e>=0) ++start[e+1];
                else if(!active_rows) memset(output(s),0,rows*sizeof(float));
            }
            int next[256];
            for(int e=0;e<256;++e) {
                next[e]=start[e];
                start[e+1]+=start[e];
            }
            for(int s=0;s<ggml_nelements(ids);++s) {
                int e=expert(s);
                if(e>=0) slots[next[e]++]=s;
            }
            if(tiled) {
                if(strip_size) assign_teams(start,team,nth*strip_size/rows,tile_threshold(w));
                for(int i=0;i<start[256];++i) {
                    groups[2*i]=slots[i]%used;
                    groups[2*i+1]=slots[i]/used;
                }
            }
            if(dynamic_rows(op)) {
                int count=0;
                for(int e=0;e<256;++e)
                    for(int i=start[e];i<start[e+1];i+=width) groups[++count]=i;
                groups[0]=count;
                ggml_threadpool_chunk_set(params->threadpool,nth);
            }
        }
#if QROX_VNNI
        static const bool prebias=[] {
            const char *v=std::getenv("QROX_IQ_PREBIAS");
            return v && !std::strcmp(v,"1");
        }();
        const bool biased=prebias && w->type==GGML_TYPE_IQ4_XS && ids->ne[1]>6 &&
                          !tiled && !native_mode(w);
#endif
        auto quant=ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float;
        if(!direct) {
            if(active_rows && streams==1) {
                for(int s=ith;s<ggml_nelements(ids);s+=nth)
                    if(expert(s)<0) memset(output(s),0,rows*sizeof(float));
            }
            for(int i=ith;i<ggml_nrows(x);i+=nth) {
                if(active_rows && streams==used && expert(i)<0) {
                    memset(output(i),0,rows*sizeof(float));
                    continue;
                }
                quant((float*)((char*)x->data+(i/streams)*x->nb[2]+(i%streams)*x->nb[1]),q+i*nb,k);
#if QROX_VNNI
                if(biased) for(int j=0;j<nb;++j) qrox::bias_iq_input(q[i*nb+j]);
#endif
            }
            ggml_barrier(params->threadpool);
        }
        auto project=[&](int e,int i,int lo,int hi,const block_q8_K *local=nullptr) {
            int n=local ? 1 : std::min(width,start[e+1]-i);
            const block_q8_K *ys[8];
            float *outs[8];
            for(int j=0;j<n;++j) {
                int s=local ? i : slots[i+j];
                ys[j]=local ? local : q+((s/used)*streams+(s%used)%streams)*nb;
                outs[j]=output(s);
            }
            auto native=[&](const auto *weights) {
                const auto *p=weights+(e*rows+lo)*nb;
                if(n==1 && native_mode(w)==2) {
                    auto dot=ggml_get_type_traits_cpu(w->type)->vec_dot;
                    for(int r=lo;r<hi;++r,p+=nb) dot(k,outs[0]+r,0,p,0,ys[0],0,1);
                    return;
                }
                for(int r=lo;r<hi;++r,p+=nb) {
                    switch(n) {
                        case 1:qrox::native_dot<1>(p,nb,ys,outs,r);break;
                        case 2:qrox::native_dot<2>(p,nb,ys,outs,r);break;
                        case 3:qrox::native_dot<3>(p,nb,ys,outs,r);break;
                        case 4:qrox::native_dot<4>(p,nb,ys,outs,r);break;
                        case 5:qrox::native_dot<5>(p,nb,ys,outs,r);break;
                        case 6:qrox::native_dot<6>(p,nb,ys,outs,r);break;
                        case 7:qrox::native_dot<7>(p,nb,ys,outs,r);break;
                        case 8:qrox::native_dot<8>(p,nb,ys,outs,r);break;
                    }
                }
            };
            if(native_mode(w)) {
                if(w->type==GGML_TYPE_Q6_K) native((const block_q6_K*)w->data);
                else if(w->type==GGML_TYPE_Q4_K) native((const block_q4_K*)w->data);
                else if(w->type==GGML_TYPE_IQ4_XS) native((const block_iq4_xs*)w->data);
                else native((const block_q5_K*)w->data);
                return;
            }
            auto tile=[&](const auto *weights) {
                const auto *p=weights+(e*rows+lo)/2*nb;
#if QROX_VNNI
                using P=std::remove_cv_t<std::remove_pointer_t<decltype(p)>>;
                if constexpr(std::is_same_v<P,qrox::PairIQ>) {
                    static const bool offset=[] {
                        const char *v=std::getenv("QROX_IQ_OFFSET");
                        return v && !std::strcmp(v,"1");
                    }();
                    if(biased) {
                        static const bool paired=[] {
                            const char *v=std::getenv("QROX_IQ_PAIR");
                            return v && !std::strcmp(v,"1");
                        }();
                        auto run=[&](auto flag) {
                            for(int r=lo;r<hi;r+=2,p+=nb) {
                                switch(n) {
                                    case 1:qrox::dot<1,true,true,decltype(flag)::value>(p,nb,ys,outs,r);break;
                                    case 2:qrox::dot<2,true,true,decltype(flag)::value>(p,nb,ys,outs,r);break;
                                    case 3:qrox::dot<3,true,true,decltype(flag)::value>(p,nb,ys,outs,r);break;
                                    case 4:qrox::dot<4,true,true,decltype(flag)::value>(p,nb,ys,outs,r);break;
                                    case 5:qrox::dot<5,true,true,decltype(flag)::value>(p,nb,ys,outs,r);break;
                                    case 6:qrox::dot<6,true,true,decltype(flag)::value>(p,nb,ys,outs,r);break;
                                    case 7:qrox::dot<7,true,true,decltype(flag)::value>(p,nb,ys,outs,r);break;
                                    case 8:qrox::dot<8,true,true,decltype(flag)::value>(p,nb,ys,outs,r);break;
                                }
                            }
                        };
                        if(paired) run(std::true_type{});
                        else run(std::false_type{});
                        return;
                    }
                    if(offset && n>=3 && ids->ne[1]>6) {
                        for(int r=lo;r<hi;r+=2,p+=nb) {
                            switch(n) {
                                case 3:qrox::dot<3,true>(p,nb,ys,outs,r);break;
                                case 4:qrox::dot<4,true>(p,nb,ys,outs,r);break;
                                case 5:qrox::dot<5,true>(p,nb,ys,outs,r);break;
                                case 6:qrox::dot<6,true>(p,nb,ys,outs,r);break;
                                case 7:qrox::dot<7,true>(p,nb,ys,outs,r);break;
                                case 8:qrox::dot<8,true>(p,nb,ys,outs,r);break;
                            }
                        }
                        return;
                    }
                }
                if constexpr(std::is_same_v<P,qrox::Pair> || std::is_same_v<P,qrox::Pair4>) {
                    if(qrox::fold_enabled()) {
                        switch(n) {
                            case 1:return qrox::folded_rows<1>(p,nb,ys,outs,lo,hi,ids->ne[1]<=6);
                            case 2:return qrox::folded_rows<2>(p,nb,ys,outs,lo,hi,ids->ne[1]<=6);
                            case 3:return qrox::folded_rows<3>(p,nb,ys,outs,lo,hi,ids->ne[1]<=6);
                            case 4:return qrox::folded_rows<4>(p,nb,ys,outs,lo,hi,ids->ne[1]<=6);
                            case 5:return qrox::folded_rows<5>(p,nb,ys,outs,lo,hi,ids->ne[1]<=6);
                            case 6:return qrox::folded_rows<6>(p,nb,ys,outs,lo,hi,ids->ne[1]<=6);
                            case 7:return qrox::folded_rows<7>(p,nb,ys,outs,lo,hi,ids->ne[1]<=6);
                            case 8:return qrox::folded_rows<8>(p,nb,ys,outs,lo,hi,ids->ne[1]<=6);
                        }
                    }
                }
#endif
                for(int r=lo;r<hi;r+=2,p+=nb) {
                    switch(n) {
                        case 1:qrox::dot<1>(p,nb,ys,outs,r);break;
                        case 2:qrox::dot<2>(p,nb,ys,outs,r);break;
                        case 3:qrox::dot<3>(p,nb,ys,outs,r);break;
                        case 4:qrox::dot<4>(p,nb,ys,outs,r);break;
                        case 5:qrox::dot<5>(p,nb,ys,outs,r);break;
                        case 6:qrox::dot<6>(p,nb,ys,outs,r);break;
                        case 7:qrox::dot<7>(p,nb,ys,outs,r);break;
                        case 8:qrox::dot<8>(p,nb,ys,outs,r);break;
                    }
                }
            };
            if(w->type==GGML_TYPE_IQ4_XS) tile((const qrox::PairIQ*)w->data);
            else if(w->type==GGML_TYPE_Q4_K) tile((const qrox::Pair4*)w->data);
            else if(w->type==GGML_TYPE_Q6_K) tile((const qrox::Pair6*)w->data);
            else tile((const qrox::Pair*)w->data);
        };
        if(direct) {
            // At B=1 each slot is independent. Partition the concatenated
            // row ranges and quantize locally to avoid a cross-core barrier.
            const int units=rows/16;
            int pos=used*units*ith/nth;
            const int end=used*units*(ith+1)/nth;
            alignas(64) block_q8_K local[8];
            GGML_ASSERT(nb<=8 && rows%16==0);
            int previous=-1;
            while(pos<end) {
                const int slot=pos/units, next=std::min(end,(slot+1)*units);
                const int lo=16*(pos-slot*units), hi=16*(next-slot*units);
                const int e=expert(slot), stream=slot%streams;
                if(e<0) memset(output(slot)+lo,0,(hi-lo)*sizeof(float));
                else {
                    if(previous!=stream) {
                        quant((float*)((char*)x->data+stream*x->nb[1]),local,k);
                        previous=stream;
                    }
                    project(e,slot,lo,hi,local);
                }
                pos=next;
            }
        } else if(dynamic_rows(op)) {
            // Disjoint row tiles across all experts. The barrier publishes the queue.
            int tile=k==512 ? 256 : 64;
            while(tile>16 && (rows/tile)*groups[0]<nth*2) tile/=2;
            const int tiles=rows/tile;
            for(int task=ith;task<groups[0]*tiles;task=ggml_threadpool_chunk_add(params->threadpool,1)) {
                int i=groups[1+task/tiles], lo=task%tiles*tile;
                project(expert(slots[i]),i,lo,lo+tile);
            }
        } else {
            if(cluster_six && width==6 && ids->ne[1]==6 && !tiled) {
                // One unit of unpack cost per group plus one per dot product.
                // Identical rounding at adjacent cuts keeps each 16-row block indivisible.
                const int units=rows/16;
                int cost=start[256];
                for(int e=0;e<256;++e) cost+=(start[e+1]-start[e]+5)/6;
                auto cut=[&](int worker) {return int(int64_t(cost)*units*worker/nth);};
                int begin=cut(ith), end=cut(ith+1);
                for(int e=0;e<256 && end>0;++e) {
                    for(int i=start[e];i<start[e+1] && end>0;i+=6) {
                        const int rate=1+std::min(6,start[e+1]-i);
                        auto row=[&](int pos) {
                            return 16*((std::clamp(pos,0,units*rate)+rate/2)/rate);
                        };
                        const int lo=row(begin), hi=row(end);
                        if(lo<hi) project(e,i,lo,hi);
                        begin-=units*rate;
                        end-=units*rate;
                    }
                }
                return true;
            }
            static const int reuse_rows=[] {
                const char *v=std::getenv("QROX_REUSE_ROWS");
                if(v && !std::strcmp(v,"local-whole")) return 4;
                if(v && !std::strcmp(v,"local")) return 3;
                if(v && !std::strcmp(v,"whole")) return 2;
                return v && !std::strcmp(v,"1") ? 1 : 0;
            }();
            if(reuse_rows>=3 && ids->ne[1]>8 && !tiled) {
                // Partition by routed inputs x 16-row blocks. Round shared cuts
                // identically so each block belongs to one worker for every input.
                const int units=rows/16, strip=reuse_rows==4 ? rows : (k==512 ? 64 : 16);
                const int64_t total=int64_t(start[256])*units;
                const int64_t begin=total*ith/nth, end=total*(ith+1)/nth;
                for(int e=0;e<256;++e) {
                    const int64_t base=int64_t(start[e])*units;
                    if(end<=base) break;
                    const int count=start[e+1]-start[e];
                    if(!count || begin>=int64_t(start[e+1])*units) continue;
                    auto cut=[&](int64_t pos) {
                        const int64_t offset=std::clamp<int64_t>(pos-base,0,int64_t(count)*units);
                        return 16*int((offset+count/2)/count);
                    };
                    for(int r=cut(begin),hi=cut(end);r<hi;r+=strip)
                        for(int i=start[e];i<start[e+1];i+=width)
                            project(e,i,r,std::min(hi,r+strip));
                }
                return true;
            }
            int group=0, tiled_count=0, tails=0;
            const bool wide=tiling()==Tiling::wide;
            // Isolate gate/up strip locality on two-worker benchmark hosts.
            static const int bench_strip=[] {
                auto *v=std::getenv("QROX_BENCH_STRIP");
                return v && !std::strcmp(v,"64") ? 64 : v && !std::strcmp(v,"32") ? 32 : 0;
            }();
            const int strip_override=wide && nth==2 && rows==512 ? bench_strip : strip_size;
            const int threshold=tile_threshold(w);
            const int visits=sparse ? groups[0] : 256;
            for(int index=0;index<visits;++index) {
                const int e=sparse ? groups[1+index] : index;
                const int count=start[e+1]-start[e];
                if(tiled && count>=threshold) {
                    TileView view(op);
                    const auto *routes=groups+2*start[e];
                    // Don't pad 1..4 live columns to 16. Both kernels scatter to
                    // disjoint slots, so no additional worker barrier is needed.
                    const int rem=count%16;
                    const int tail=tiling()==Tiling::tail4 && count>16 && rem<=4 ? rem : 0;
                    const int full=count-tail;
                    if(native_mode(w) ? ggml_compute_forward_mul_mat_id_tiled(params,&view.dst,e,full,routes,scratch)
                                      : qrox_tiled_pairs(params,&view.dst,e,full,routes,scratch,strip_size ? team[e] : wide ? tiled_count : -1,strip_override)) {
                        if(tail) {
                            const int worker=(ith+tails)%nth;
                            const int lo=16*((rows/16)*worker/nth), hi=16*((rows/16)*(worker+1)/nth);
                            if(lo!=hi) project(e,start[e]+full,lo,hi);
                            ++tails;
                        }
                        ++tiled_count;
                        continue;
                    }
                }
                if((reuse_rows==1 || reuse_rows==2) && ids->ne[1]>8 && count>width) {
                    // Keep the same rows on one core across all groups of this expert.
                    // Both shapes process 32K weights per strip. Rotate between experts.
                    const int worker=(ith+group)%nth;
                    const int lo=16*((rows/16)*worker/nth), hi=16*((rows/16)*(worker+1)/nth);
                    const int strip=reuse_rows==2 ? rows : (k==512 ? 64 : 16);
                    for(int r=lo;r<hi;r+=strip)
                        for(int i=start[e];i<start[e+1];i+=width)
                            project(e,i,r,std::min(hi,r+strip));
                    ++group;
                    continue;
                }
                for(int i=start[e];i<start[e+1];i+=width,++group) {
                    int worker=(ith+group)%nth;
                    int lo=16*((rows/16)*worker/nth), hi=16*((rows/16)*(worker+1)/nth);
                    if(lo!=hi) project(e,i,lo,hi);
                }
            }
            if(tiled && ith==0 && std::getenv("QROX_ROUTES"))
                fprintf(stderr,"QROX_TILED K=%d tokens=%lld experts=%d type=%s team_strip=%d tails=%d\n",k,(long long)ids->ne[1],tiled_count,ggml_type_name(w->type),strip_size,tails);
        }
        return true;
    }
};
