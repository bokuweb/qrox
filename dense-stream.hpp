#include <cstring>
// Walk every Q8_0 matrix once per iteration. No activation dependencies:
// this measures weight streaming and graph execution, not end-to-end inference.
struct DenseShape { int k, rows, count; };
static constexpr DenseShape qwen4_dense[]={
    {256,8192,81},{512,2048,40},{2048,512,100},{4096,2048,40},
    {8192,256,1},{8192,260,80},{2048,64,30},{2048,8192,10},
    {2048,12288,30},{2048,248320,1}
};
static void stream(int nth,int reps,ggml_threadpool *pool) {
    const char *packed_batch=getenv("QROX_STREAM_PACKED_BATCH");
    const bool seven=getenv("QROX_STREAM_SEVEN");
    const bool eight=getenv("QROX_STREAM_EIGHT");
    const bool batch=seven || eight || getenv("QROX_STREAM_BATCH");
    const bool exact=batch && getenv("QROX_STREAM_BATCH_DOT");
    const bool decode=getenv("QROX_STREAM_NATIVE_DECODE");
    const bool native=batch || decode || getenv("QROX_STREAM_VERIFY_ROWS");
    // One matrix per body shape at observed six-sequence graph widths.
    const bool wide=getenv("QROX_STREAM_WIDE");
    const bool small=getenv("QROX_STREAM_SMALL");
    const bool body=getenv("QROX_STREAM_BODY");
    const bool logits=getenv("QROX_STREAM_LOGITS");
    if(wide && (native || small || body || logits)) std::abort();
    if(logits && (native || small || body)) std::abort();
    const bool solo=getenv("QROX_SOLO");
    const char *dump=solo ? getenv("QROX_SOLO_DUMP") : getenv("QROX_STREAM_DUMP");
    FILE *fp=dump ? fopen(dump,"wb") : nullptr;
    if(dump && !fp) { perror(dump); std::exit(1); }
    auto *ctx=ggml_init({(small?64ULL:2400ULL)<<20,nullptr,false});
    struct Matrix { ggml_tensor *w[2]; ggml_backend_buffer_t buf; };
    std::vector<Matrix> matrices;
    std::mt19937 rng(879);
    auto draw=[&] {return (int(rng()%2001)-1000)/1024.f;};
    size_t bytes=0;
    for(auto [k,rows,count]:qwen4_dense) {
        if(wide && rows==248320) continue;
        if(logits && rows!=248320) continue;
        if(small && rows>=8192) continue;
        std::vector<float> sample(k*16);
        for(int n=0;n<(small || wide ? 1 : count);++n) {
            auto *w=ggml_new_tensor_2d(ctx,GGML_TYPE_Q8_0,k,rows);
            bytes+=ggml_nbytes(w);
            for(int r=0;r<rows;r+=16) {
                std::generate(sample.begin(),sample.end(),draw);
                ggml_quantize_chunk(w->type,sample.data(),(char*)w->data+r*w->nb[1],0,std::min(16,rows-r),k,nullptr);
            }
            auto *packed=w;
            auto buf=native || (body && rows==248320) ? nullptr : install_pack(ctx,packed);
            matrices.push_back({{w,packed},buf});
        }
    }
    if(logits && (matrices.size()!=1 || bytes!=540344320ULL)) std::abort();
    if(!wide && !small && !logits && (matrices.size()!=413 || bytes!=2401189888ULL)) std::abort();
    const bool verify_widths=getenv("QROX_VERIFY_WIDTHS");
    const bool long_prompt=getenv("QROX_STREAM_512");
    for(int b:{1,2,3,4,5,6,7,8,9,17,128,512,1152,1194,2046,2047}) {
        if(wide!=(b>512)) continue;
        if((logits || getenv("QROX_STREAM_TRACE")) && b>5) continue;
        if(packed_batch) {
            if(b<2 || b>8 || !strchr(!strcmp(packed_batch,"1") ? "78" : packed_batch,'0'+b)) continue;
        } else if(batch) {
            if(seven ? b!=7 : eight ? b!=8 : (b<2 || b>6)) continue;
        } else if(decode) {
            if(b!=1) continue;
        } else if(native) {
            if((b<2 || b>5) && !(small && b==17)) continue;
        } else if(b==17) continue;
        if(long_prompt!=(b==512)) continue;
        if(getenv("QROX_PREFILL_ONLY") && b<16) continue;
        if(!packed_batch && !wide && !native && !long_prompt && (verify_widths ? b==128 : (b!=1 && b!=6 && b!=128))) continue;
        if(getenv("QROX_SHORT_VERIFY") && (b<2 || b>4)) continue;
        if(getenv("QROX_MTP_WIDTHS") && (b<2 || b>5)) continue;
        if(getenv("QROX_DECODE_ONLY") && b!=1 && b!=6) continue;
        if(solo && b!=1) continue;
        const size_t count=matrices.size()-(b>=128 && matrices.back().w[0]->ne[1]==248320);
        // Keep both weights resident. At B=512 the independent FP32 inputs
        // and reference/packed outputs alone would otherwise need 7.48 GiB.
        const size_t chunk=wide ? 1 : long_prompt ? 16 : count;
        const int runs=b>=128 ? std::max(1,reps/4) : reps;
        std::vector<double> ms[2];
        for(auto &v:ms) v.resize(runs);
        size_t streamed=0;
        float error=0;
        const bool shapes=getenv("QROX_STREAM_SHAPES");
        size_t shape_first=0;
        std::vector<double> shape_ms(runs), shape_base(runs);
        for(size_t first=0;first<count;) {
            const auto *weight=matrices[first].w[0];
            auto same=[&](size_t index) {
                const auto *other=matrices[index].w[0];
                return other->ne[0]==weight->ne[0] && other->ne[1]==weight->ne[1];
            };
            size_t last=std::min(count,first+chunk);
            if(shapes) {
                last=first+1;
                while(last<count && last-first<chunk && same(last)) ++last;
            }
            size_t need=64ULL<<20;
            for(size_t i=first;i<last;++i) {
                const auto *w=matrices[i].w[0];
                need+=(w->ne[0]+2*w->ne[1])*b*sizeof(float);
            }
            auto *c=ggml_init({need,nullptr,false});
            ggml_cgraph *g[]={ggml_new_graph(c),ggml_new_graph(c)};
            std::vector<ggml_tensor*> out[2];
            for(size_t i=first;i<last;++i) {
                auto &m=matrices[i];
                streamed+=ggml_nbytes(m.w[0]);
                auto *x=ggml_new_tensor_2d(c,GGML_TYPE_F32,m.w[0]->ne[0],b);
                std::generate_n((float*)x->data,ggml_nelements(x),draw);
                for(int j=0;j<2;++j) {
                    auto *y=ggml_mul_mat(c,m.w[j],x);
                    if(logits && !j && b>=2) ggml_mul_mat_set_hint(y,GGML_HINT_QROX_VERIFY_ROWS);
                    if(body && j && b==1 && getenv("QROX_STREAM_TRACE") && getenv("QROX_NATIVE_ROWS"))
                        ggml_mul_mat_set_hint(y,GGML_HINT_QROX_DECODE_ROWS);
                    if(body && j && b>=2 && b<=5 && getenv("QROX_STREAM_TRACE"))
                        ggml_mul_mat_set_hint(y,GGML_HINT_QROX_VERIFY_ROWS);
                    if(batch && exact && !j) ggml_mul_mat_set_hint(y,GGML_HINT_QROX_VERIFY_DOT);
                    if(decode || batch) {
                        if(j) ggml_mul_mat_set_hint(y,GGML_HINT_QROX_DECODE_ROWS);
                    } else if(native) ggml_mul_mat_set_hint(y,j ? GGML_HINT_QROX_VERIFY_ROWS : GGML_HINT_QROX_VERIFY_DOT);
                    ggml_build_forward_expand(g[j],y);
                    out[j].push_back(y);
                }
            }
            ggml_cplan plan[2];
            std::vector<uint8_t> work[2];
            for(int j=0;j<2;++j) {
                plan[j]=ggml_graph_plan(g[j],nth,pool);
                work[j].resize(plan[j].work_size);
                plan[j].work_data=work[j].data();
            }
            for(int i=-1;i<runs;++i) for(int m=0;m<2;++m) {
                int j=m^(i&1);
                auto start=Clock::now();
                if(ggml_graph_compute(g[j],plan+j)!=GGML_STATUS_SUCCESS) std::abort();
                if(i>=0) {
                    double elapsed=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
                    ms[j][i]+=elapsed;
                    if(shapes) (j ? shape_ms : shape_base)[i]+=elapsed;
                }
            }
            for(size_t t=0;t<out[0].size();++t) {
                auto *a=(float*)out[0][t]->data, *z=(float*)out[1][t]->data;
                if(fp && fwrite(z,ggml_nbytes(out[1][t]),1,fp)!=1) std::exit(1);
                if(native && (!batch || exact) && std::memcmp(a,z,ggml_nbytes(out[0][t]))) {
                    fprintf(stderr,"Verification rows differ B=%d matrix=%zu\n",b,t);
                    std::exit(1);
                }
                for(int64_t i=0;i<ggml_nelements(out[0][t]);++i) {
                    float diff=std::abs(a[i]-z[i]);
                    if(!(diff<=0.0001f+0.000003f*std::abs(a[i]))) {
                        fprintf(stderr,"Q8 stream mismatch B=%d matrix=%zu index=%lld abs=%g\n",b,t,(long long)i,diff);
                        std::exit(1);
                    }
                    error=std::max(error,diff);
                }
            }
            ggml_free(c);
            if(shapes && (last==count || !same(last))) {
                std::sort(shape_ms.begin(),shape_ms.end());
                std::sort(shape_base.begin(),shape_base.end());
                printf("Shape B=%d k=%lld rows=%lld count=%zu candidate_ms=%.3f base_ms=%.3f\n",
                       b,(long long)weight->ne[0],(long long)weight->ne[1],last-shape_first,
                       (shape_ms[(runs-1)/2]+shape_ms[runs/2])/2,
                       (shape_base[(runs-1)/2]+shape_base[runs/2])/2);
                std::fill(shape_base.begin(),shape_base.end(),0.);
                std::fill(shape_ms.begin(),shape_ms.end(),0.);
                shape_first=last;
            }
            first=last;
        }
        for(auto &v:ms) std::sort(v.begin(),v.end());
        auto median=[&](int j){return (ms[j][(runs-1)/2]+ms[j][runs/2])/2;};
        if(decode || batch) printf("NativeRows B=%d matrices=%zu bytes=%zu runs=%d max_abs=%g base_ms=%.3f rows_ms=%.3f %.3fx\n",
               b,count,streamed,runs,error,median(0),median(1),median(0)/median(1));
        else if(native) printf("VerifyRows B=%d matrices=%zu bytes=%zu runs=%d max_abs=%g dot_ms=%.3f rows_ms=%.3f %.3fx\n",
               b,count,streamed,runs,error,median(0),median(1),median(0)/median(1));
        else printf("Stream B=%d matrices=%zu bytes=%zu runs=%d max_abs=%g base_ms=%.3f packed_ms=%.3f %.3fx\n",
               b,count,streamed,runs,error,median(0),median(1),median(0)/median(1));
        fflush(stdout);
    }
    for(auto &m:matrices) if(m.buf) ggml_backend_buffer_free(m.buf);
    ggml_free(ctx);
    if(fp && fclose(fp)) std::exit(1);
}
