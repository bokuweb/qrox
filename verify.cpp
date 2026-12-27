// Compare identical prefixes of decode and prefill against a single-thread ggml reference.
#include "ggml.h"
#include "ggml-cpu.h"
#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include "repack-test.hpp"
#include "qrox-shortlist.hpp"
#include "qrox-routing.hpp"

static void routing() {
    const float w[] = {8, 4, 3, 1, 1, 1, 1, 1};
    const int32_t ids[] = {9, 255, 13, 0, 62, 11, 5, 1};
    for (int pct : {70, 80, 90, 95, 100}) {
        float out[8];
        int32_t chosen[8];
        qrox_trim_weights(out, w, pct);
        qrox_mask_ids(chosen, ids, out);
        int count = pct == 70 ? 3 : pct == 80 ? 4 : pct == 90 ? 6 : pct == 95 ? 7 : 8;
        float sum = 0;
        for (int j = 0; j < 8; ++j) {
            if (chosen[j] != (j < count ? ids[j] : -1)) std::abort();
            if (j < count && std::abs(out[j]*8 - out[0]*w[j]) > 1e-5f) std::abort();
            sum += out[j];
        }
        if (std::abs(sum-20) > 1e-5f) std::abort();
    }
    const int32_t batch[]={0,255,3,4,5,6,7,8,-1, 4,3,9,255,0,5,6,7,-1};
    const float values[]={8,4,3,2,1,1,1,1, 8,4,3,2,1,1,1,1};
    float result[16];
    auto stats=qrox_shared_routes(result,values,batch,9,2,2);
    if(stats.before!=9 || stats.after!=4 || stats.slots!=8) std::abort();
    for(int t=0;t<2;++t) {
        float total=0;
        for(int j=0;j<8;++j) {
            if((result[t*8+j]>0)!=(j<2 || j==3 || j==2+t*2)) std::abort();
            total+=result[t*8+j];
        }
        if(std::abs(total-21)>1e-5f) std::abort();
    }
    float out[8];
    // The first token cannot see future routes. The second can reuse 255
    // and 0 only when the two tokens belong to the same sequence.
    for (int width : {1,2}) {
        stats=qrox_shared_routes(result,values,batch,9,2,2,width,0);
        if(stats.slots!=(width==1 ? 4 : 6)) std::abort();
        for(int t=0;t<2;++t) {
            float total=0;
            for(int j=0;j<8;++j) {
                if((result[t*8+j]>0)!=(j<2 || (width==2 && t && (j==3 || j==4)))) std::abort();
                total+=result[t*8+j];
            }
            if(std::abs(total-21)>1e-5f) std::abort();
        }
    }
    // Token one needs expert 255 to reach 50%. Token two can reuse that
    // expert and 0 only inside the same sequence. No future-token leakage.
    for (int width : {1,2}) {
        stats=qrox_shared_routes(result,values,batch,9,2,1,width,50);
        if (stats.before!=9 || stats.after!=(width==1 ? 4 : 3) ||
            stats.slots!=(width==1 ? 4 : 5)) std::abort();
        for (int t=0;t<2;++t) {
            float total=0;
            for (int j=0;j<8;++j) {
                const bool keep=t==0 || width==1 ? j<2 : j==0 || j==3 || j==4;
                if ((result[t*8+j]>0)!=keep) std::abort();
                total+=result[t*8+j];
            }
            if (std::abs(total-21)>1e-5f) std::abort();
        }
    }
    // Compare each output to processing its own prefix alone. Also check
    // coverage before normalization, independently of the route count.
    std::mt19937 gen(13);
    constexpr int width=17, tokens=3*width;
    float mass[tokens*8], full[tokens*8], prefix[width*8];
    int32_t routes[tokens*8], pool[32];
    for (int j=0;j<32;++j) pool[j]=j;
    for (int i=0;i<tokens*8;i+=8) {
        std::shuffle(pool,pool+32,gen);
        std::copy_n(pool,8,routes+i);
        for (int j=0;j<8;++j) mass[i+j]=1+gen()%100;
        std::sort(mass+i,mass+i+8);
        std::reverse(mass+i,mass+i+8);
    }
    for (int pct : {40,50,60}) {
        qrox_shared_routes(full,mass,routes,8,tokens,1,width,pct);
        for (int t=0;t<tokens;++t) {
            int start=8*(t-t%width), n=t%width+1;
            qrox_shared_routes(prefix,mass+start,routes+start,8,n,1,n,pct);
            if (std::memcmp(full+8*t,prefix+8*(n-1),8*sizeof(float))) std::abort();
            float sum=0, kept=0, scaled=0;
            for (int j=8*t;j<8*(t+1);++j) {
                sum+=mass[j];
                if (full[j]>0) kept+=mass[j];
                scaled+=full[j];
            }
            if (100*kept<pct*sum || std::abs(scaled-sum)>0.001f) std::abort();
        }
    }
    const float even[] = {1,1,1,1,1,1,1,1};
    qrox_trim_weights(out, even, 90);
    if (std::memcmp(out, even, sizeof(out))) std::abort();
}

static void code128_shortlist() {
    constexpr int total = 248320;
    std::vector<int32_t> ids(131072);
    const std::string ascii = "Iterator", non_ascii = "言語";
    std::vector<int32_t> reserved;
    for (int i = total - 2050; i < total; ++i) reserved.push_back(i);
    qrox_select_tokens(ids.data(), ids.size(), total, 8192,
        [&](int32_t id) -> const std::string & { return id % 2 ? ascii : non_ascii; },
        reserved, qrox_priority::code);
    // All low IDs, ASCII pieces and reserved IDs fit, including the last vocabulary entry.
    if (!std::is_sorted(ids.begin(), ids.end()) ||
        std::adjacent_find(ids.begin(), ids.end()) != ids.end() ||
        ids.front() != 0 || ids.back() != total - 1) std::abort();
    for (int i = 0; i < total; ++i) {
        if ((i < 8192 || i % 2 || i >= total - 2050) &&
            !std::binary_search(ids.begin(), ids.end(), i)) std::abort();
    }
    puts("PASS code128 shortlist");
}

static void shortlist(int columns, int threads) {
    auto * ctx = ggml_init({8ULL << 20, nullptr, false});
    const std::vector<std::string> pieces = {"a", "b", "c", "言語", "漢", "で", "字", "カナ", "。", "\xe3"};
    constexpr int retained = 6;
    int32_t selected[retained];
    const std::vector<std::string> code_pieces = {"a","b","字","word","=>","_name",".iter","日"};
    qrox_select_tokens(selected, retained, code_pieces.size(), 2,
        [&](int32_t id) -> const std::string & { return code_pieces.at(id); }, {7,7}, qrox_priority::code);
    const int code_ids[] = {0,1,4,5,6,7};
    if (!std::equal(selected, selected+retained, code_ids)) std::abort();
    auto piece = [&](int32_t i) -> const std::string & { return pieces.at(i); };
    qrox_select_tokens(selected, retained, pieces.size(), 2, piece, {3, 1, 3, -1, 99});
    const int with_prompt[] = {0, 1, 3, 5, 7, 8};
    if (!std::equal(selected, selected+retained, with_prompt)) std::abort();
    qrox_select_tokens(selected, retained, pieces.size(), 2, piece, {}, qrox_priority::merged_han);
    const int merged[] = {0, 1, 3, 5, 7, 8};
    if (!std::equal(selected, selected+retained, merged)) std::abort();
    qrox_select_tokens(selected, retained, pieces.size(), 2, piece, {2, 3, 4, 5, 6, 6});
    const int truncated[] = {0, 1, 3, 4, 5, 6};
    if (!std::equal(selected, selected+retained, truncated)) std::abort();
    // Prefer the multilingual tail, full-width symbols and acronyms to earlier Han.
    auto ja_piece = [](int32_t i) -> std::string {
        switch (i) {
            case 2: return "漢";
            case 3: return " CPU";
            case 4: return "（";
            case 150000: return "処理";
            default: return "x";
        }
    };
    qrox_select_tokens(selected, retained, 150001, 2, ja_piece, {9}, qrox_priority::japanese);
    const int japanese[] = {0, 1, 3, 4, 9, 150000};
    if (!std::equal(selected, selected+retained, japanese)) std::abort();
    auto * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, retained);
    auto * idx = static_cast<int32_t *>(ids->data);
    qrox_select_tokens(idx, retained, pieces.size(), 2,
            [&](int32_t i) -> const std::string & { return pieces.at(i); });
    const int expected[] = {0, 1, 4, 5, 7, 8};
    if (!std::equal(idx, idx+retained, expected)) std::abort();
    auto * scores = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, retained, columns);
    auto * graph = ggml_new_graph(ctx);
    auto * result = qrox_expand_scores(ctx, scores, ids, pieces.size());
    ggml_build_forward_expand(graph, result);
    for (int pass : {0, 1}) {
        for (int i = 0; i < columns*retained; ++i) ggml_set_f32_1d(scores, i, i+100*pass);
        if (ggml_graph_compute_with_ctx(ctx, graph, threads) != GGML_STATUS_SUCCESS) std::abort();
        for (int c = 0; c < columns; ++c) {
            for (size_t id = 0; id < pieces.size(); ++id) {
                auto * pos = std::find(idx, idx+retained, int(id));
                float want = pos == idx+retained ? -INFINITY : float(c*retained+(pos-idx)+100*pass);
                if (ggml_get_f32_1d(result, c*pieces.size()+id) != want) std::abort();
            }
        }
    }
    ggml_free(ctx);
    printf("PASS shortlist columns=%d threads=%d\n", columns, threads);
}

static void check(ggml_type type, int k, int rows, int streams, int threads) {
    auto * ctx = ggml_init({384ULL << 20, nullptr, false});
    auto * w = ggml_new_tensor_3d(ctx, type, k, rows, 256);
    std::mt19937 rng(42);
    std::vector<float> data(k*rows);
    auto random_value = [&]() { return float(int(rng()%2001)-1000)/1024; };
    const int chosen[] = {255, 13, 9, 40, 101, 78, 0, 7};
    memset(w->data,0,ggml_nbytes(w));
    for (int e : chosen) {
        std::generate(data.begin(), data.end(), random_value);
        ggml_quantize_chunk(type, data.data(), (char *)w->data + e*w->nb[2], 0, rows, k, nullptr);
    }
    const char *width=getenv("QROX_EXPERT_WIDTH");
    bool skew=type==GGML_TYPE_Q6_K && width && !strcmp(width,"skew");
    bool hot=width && (!strcmp(width,"hot") || !strcmp(width,"wide"));
    bool tail=width && !strcmp(width,"tail4");
    int longest=hot ? 256 : (skew || tail) ? 65 : 25;
    std::vector<float> inputs(longest*streams*k);
    std::generate(inputs.begin(), inputs.end(), random_value);
    float max_err=0;
    std::vector<float> ref;
    ggml_backend_buffer_t buf=nullptr;
    for (int n : {longest,1,2,4,6,8,9,12,13,24,25,31,32,33,63,64,65,256}) {
        if(n>longest) continue;
        if(n==1 && pack_type(type) && getenv("QROX_PACK") && strcmp(getenv("QROX_PACK"),"0")) buf=install_pack(ctx,w);
        auto * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, streams, n);
        memcpy(x->data, inputs.data(), ggml_nbytes(x));
        auto * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 8, n);
        for (int i=0; i<8*n; ++i)
            ((int32_t *)ids->data)[i] = i%17 == 3 && (!skew || (i+i/8)%8!=0) ? -1 : chosen[(i+i/8)%8];
        if(hot || tail) {
            // Same prefixes before and after packing. Mix hits on both sides of
            // the tile and remainder thresholds with skipped slots.
            const int tail_hits[]={16,17,18,19,20,21,36,65};
            const int hits[]={15,16,17,31,32,33,127,256};
            for(int i=0;i<8*n;++i) {
                const int e=(i+i/8)%8;
                ((int32_t *)ids->data)[i]=i/8<(tail ? tail_hits[e] : hits[e]) ? chosen[e] : -1;
            }
        }
        auto * y = ggml_mul_mat_id(ctx,w,x,ids);
        auto * g = ggml_new_graph(ctx);
        ggml_build_forward_expand(g,y);
        memset(y->data, 0xff, ggml_nbytes(y));
        if (ggml_graph_compute_with_ctx(ctx,g,ref.empty() ? 1 : threads) != GGML_STATUS_SUCCESS) std::abort();
        const float * actual = (float *)y->data;
        if(n==256 && !ref.empty() && getenv("QROX_DUMP_TEAMS")) {
            static FILE *dump=fopen(getenv("QROX_DUMP_TEAMS"),"wb");
            if(!dump || fwrite(actual,1,ggml_nbytes(y),dump)!=ggml_nbytes(y)) std::abort();
        }
        if (ref.empty()) ref.assign(actual, actual+ggml_nelements(y));
        for (int i=0; i<ggml_nelements(y); ++i) {
            max_err=std::max(max_err,std::abs(actual[i]-ref[i]));
            if (!std::isfinite(actual[i]) || std::abs(actual[i]-ref[i]) > 0.0001f) {
                fprintf(stderr,"%s n=%d i=%d got %g expected %g\n",ggml_type_name(type),n,i,actual[i],ref[i]);
                std::exit(1);
            }
        }
    }
    printf("PASS %s %d x %d max_abs=%g\n",ggml_type_name(type),k,rows,max_err);
    if(buf) ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}
#ifdef QROX_FUSION
static void fusion(int n) {
    auto *ctx=ggml_init({384ULL<<20,nullptr,false});
    auto *gate=ggml_new_tensor_3d(ctx,GGML_TYPE_Q4_K,2048,512,256);
    auto *up=ggml_dup_tensor(ctx,gate);
    auto *x=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,2048,1,n);
    auto *ids=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,8,n);
    std::mt19937 rng(18);
    auto draw=[&]{return (int(rng()%2001)-1000)/4096.f;};
    std::vector<float> data(2048*512);
    for(auto *w:{gate,up}) for(int e=0;e<8;e++) {
        std::generate(data.begin(),data.end(),draw);
        ggml_quantize_chunk(w->type,data.data(),(char*)w->data+e*w->nb[2],0,512,2048,nullptr);
    }
    std::generate_n((float*)x->data,ggml_nelements(x),draw);
    for(int i=0;i<8*n;i++) ((int*)ids->data)[i]=i==2?-1:(i+i/8)%8;
    std::vector<float> expected;
    double median[2];
    auto params=ggml_threadpool_params_default(2);
    auto *pool=ggml_threadpool_new(&params);
    for(bool preserve:{true,false}) {
        auto *a=ggml_mul_mat_id(ctx,gate,x,ids);
        auto *b=ggml_mul_mat_id(ctx,up,x,ids);
        if(preserve) ggml_set_output(a);
        auto *y=ggml_swiglu_split(ctx,a,b);
        auto *g=ggml_new_graph(ctx);
        ggml_build_forward_expand(g,y);
        memset(a->data,0xff,ggml_nbytes(a));
        auto plan=ggml_graph_plan(g,2,pool);
        std::vector<uint8_t> work(plan.work_size);
        plan.work_data=work.data();
        std::vector<double> samples;
        for(int rep=-3;rep<20;rep++) {
            auto begin=std::chrono::steady_clock::now();
            if(ggml_graph_compute(g,&plan)!=GGML_STATUS_SUCCESS) std::abort();
            if(rep>=0) samples.push_back(std::chrono::duration<double,std::micro>(
                std::chrono::steady_clock::now()-begin).count());
        }
        std::sort(samples.begin(),samples.end());
        median[preserve]=samples[10];
        auto *v=(float*)y->data;
        if(preserve) expected.assign(v,v+ggml_nelements(y));
        else {
            if(!std::isnan(*(float*)a->data)) {fprintf(stderr,"Fusion skipped\n");std::abort();}
            for(int i=0;i<ggml_nelements(y);++i) if(!(std::abs(v[i]-expected[i])<0.0001f)) std::abort();
        }
    }
    ggml_threadpool_free(pool);
    printf("PASS fusion n=%d two_threads plain_us=%.1f fused_us=%.1f %.3fx\n",
           n,median[1],median[0],median[1]/median[0]);
    ggml_free(ctx);
}
#endif
int main(int argc, char **argv) {
    routing();
    if (argc==2 && !std::strcmp(argv[1],"--routing")) {
        puts("PASS routing");
        return 0;
    }
    int threads=argc==2 ? std::atoi(argv[1]) : 7;
    if(argc>2 || threads<1 || threads>256) return 2;
    ggml_cpu_init();
    code128_shortlist();
    for (int columns : {1, 6}) shortlist(columns, threads);
#ifdef QROX_FUSION
    fusion(1); fusion(6);
#endif
    for (auto t : {GGML_TYPE_IQ4_XS, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K}) check(t,2048,512,1,threads);
    for (auto t : {GGML_TYPE_Q5_K, GGML_TYPE_Q6_K}) check(t,512,2048,8,threads);
}
