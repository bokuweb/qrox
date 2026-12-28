// Greedy verification of independent, externally drafted completions.
#include "llama.h"
#include "ggml-cpu.h"
#include <cstdlib>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <chrono>
#include <iostream>
#include <stdexcept>
#include <vector>

using json=nlohmann::json;
using Tokens=std::vector<llama_token>;
using Clock=std::chrono::steady_clock;
constexpr int width=6, limit=128, capacity=2048;
static double elapsed(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now()-start).count();
}

int main(int argc,char **argv) try {
    if(argc!=4) throw std::runtime_error("usage: fused-six MODEL THREADS UBATCH < requests.jsonl");
    llama_backend_init();
    auto mp=llama_model_default_params();
    mp.n_gpu_layers=0;
    const char *pack=std::getenv("QROX_FUSED_PACK");
    mp.use_extra_bufts=pack && std::string(pack)=="1";
    if(mp.use_extra_bufts && !ggml_cpu_has_avx512_vnni())
        throw std::runtime_error("packed fused-six requires AVX-512 VNNI");
    auto model=llama_model_load_from_file(argv[1],mp);
    if(!model) throw std::runtime_error("model load failed");
    auto vocab=llama_model_get_vocab(model);
    auto cp=llama_context_default_params();
    cp.n_threads=cp.n_threads_batch=std::stoi(argv[2]);
    cp.n_ctx=cp.n_batch=width*capacity;
    cp.n_ubatch=std::stoi(argv[3]);
    cp.n_seq_max=width;
    cp.kv_unified=false;
    auto ctx=llama_init_from_model(model,cp);
    if(!ctx) throw std::runtime_error("context creation failed");
    auto batch=llama_batch_ext_init(ctx);
    auto add=[&](int s, int pos, llama_token t, bool out) {
        int i=llama_batch_ext_add_token(batch,s,t);
        if(i<0 || !llama_batch_ext_set_pos(batch,i,&pos) ||
           !llama_batch_ext_set_output_logits(batch,i,out)) throw std::runtime_error("invalid batch");
        return i;
    };
    auto decode=[&]() {
        if(llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch)) throw std::runtime_error("decode failed");
    };
    auto greedy=[&](int i) -> llama_token {
        auto p=llama_get_logits_ith(ctx,i);
        if(!p) throw std::runtime_error("missing logits");
        return std::max_element(p,p+llama_vocab_n_tokens(vocab))-p;
    };
    auto tokenize=[&](const std::string &text,bool prompt) {
        Tokens t(text.size()+16);
        int n=llama_tokenize(vocab,text.data(),text.size(),t.data(),t.size(),prompt,prompt);
        if(n<0) throw std::runtime_error("tokenization failed");
        t.resize(n);
        return t;
    };
    // The CPU backend pauses its previous pool on the next graph even
    // after llama_detach_threadpool. Keep it alive through that switch.
    ggml_threadpool_t previous=nullptr;
    std::string line;
    while(std::getline(std::cin,line)) {
        auto start=Clock::now();
        auto docs=json::parse(line);
        if(docs.size()!=width) throw std::runtime_error("expected six requests");
        // Share PLE projections across microbatches only within this request group.
        ggml_threadpool_t pool=nullptr;
        const char *persistent=std::getenv("QROX_FUSED_POOL");
        if(persistent && std::string(persistent)=="1") {
            auto params=ggml_threadpool_params_default(cp.n_threads);
            pool=ggml_threadpool_new(&params);
            if(!pool) throw std::runtime_error("threadpool allocation failed");
            llama_attach_threadpool(ctx,pool,nullptr);
        }
        llama_memory_clear(llama_get_memory(ctx),true);
        llama_batch_ext_clear(batch);
        Tokens prompts[width], drafts[width], result[width];
        int first[width], inputs=0, candidates=0, padding=0;
        size_t longest=0;
        bool pad=docs.at(0).value("pad",false);
        for(int s=0;s<width;s++) {
            auto &p=prompts[s], &d=drafts[s];
            p=tokenize(docs.at(s).at("prompt"),true);
            d=tokenize(docs.at(s).at("draft"),false);
            if(p.empty() || p.size()+limit>capacity) throw std::runtime_error("prompt outside context");
            if(d.size()>=limit) d.clear();
            inputs+=p.size();
            candidates+=d.size();
            longest=std::max(longest,p.size()+d.size());
        }
        for(int s=0;s<width;s++) {
            const auto &p=prompts[s], &d=drafts[s];
            for(int j=0;j<int(p.size());j++) first[s]=add(s,j,p[j],j+1==int(p.size()));
            for(int j=0;j<int(d.size());j++) add(s,p.size()+j,d[j],true);
            // No later generation continues from this state. Causal attention
            // cannot see the filler after the last checked output.
            if(pad) for(size_t j=p.size()+d.size();j<longest;j++) {
                add(s,j,p.back(),false);
                padding++;
            }
        }
        decode();
        if(previous) ggml_threadpool_free(previous);
        previous=pool;
        std::vector<int> pending;
        json accepted=json::array();
        for(int s=0;s<width;s++) {
            auto &d=drafts[s];
            int j=0;
            while(j<int(d.size()) && greedy(first[s]+j)==d[j]) j++;
            accepted.push_back(j);
            if(j==int(d.size()) && llama_vocab_is_eog(vocab,greedy(first[s]+j))) result[s]=d;
            else pending.push_back(s);
        }
        double verify=elapsed(start);
        int misses=pending.size();
        if(misses) {
            // Discard all speculative recurrent state before restarting failed sequences.
            llama_memory_clear(llama_get_memory(ctx),true);
            for(int step=0;step<limit && !pending.empty();step++) {
                llama_batch_ext_clear(batch);
                for(int s:pending) {
                    const auto &p=prompts[s];
                    if(!step) {
                        for(int j=0;j<int(p.size());j++) first[s]=add(s,j,p[j],j+1==int(p.size()));
                    } else first[s]=add(s,p.size()+step-1,result[s].back(),true);
                }
                decode();
                std::vector<int> next;
                for(int s:pending) {
                    auto id=greedy(first[s]);
                    if(!llama_vocab_is_eog(vocab,id)) {
                        result[s].push_back(id);
                        next.push_back(s);
                    }
                }
                pending.swap(next);
            }
        }
        json answers=json::array();
        for(auto &t:result) {
            std::string text(65536,0);
            int n=llama_detokenize(vocab,t.data(),t.size(),text.data(),text.size(),true,false);
            if(n<0) throw std::runtime_error("detokenization failed");
            text.resize(n);
            answers.push_back(text);
        }
        if(pool) llama_detach_threadpool(ctx);
        std::cout<<json{{"padding",padding},{"input_tokens",inputs},{"draft_tokens",candidates},{"matches",accepted},
                        {"fallback",misses},{"verify_seconds",verify},{"seconds",elapsed(start)},
                        {"answers",answers}}.dump()<<std::endl;
    }
    llama_batch_ext_free(batch);
    llama_free(ctx);
    if(previous) ggml_threadpool_free(previous);
    llama_model_free(model);
    llama_backend_free();
} catch(const std::exception &e) {
    std::cerr<<e.what()<<std::endl;
    return 1;
}
