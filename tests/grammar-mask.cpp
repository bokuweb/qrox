// Emit one byte per vocabulary entry for differential testing. See profiles/nano.md.
#include "llama.h"

#include <chrono>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <vector>

int main(int argc, char ** argv) {
    if (argc != 2) return 1;
    auto cfg = llama_model_default_params();
    cfg.vocab_only = true;
    auto * model = llama_model_load_from_file(argv[1], cfg);
    if (!model) return 2;
    auto * vocab = llama_model_get_vocab(model);
    const int n = llama_vocab_n_tokens(vocab);
    if (n < 4096) return 3;
    std::vector<llama_token_data> data(n);
    using clock = std::chrono::steady_clock;
    clock::duration elapsed{};
    bool split = false;
    std::vector<llama_token_data> other(n);
    // Populate with pre-masked logits. Same-sized grammars differing only
    // by one literal must still produce different masks while both are live.
    auto * first = llama_sampler_init_grammar(vocab, R"(root ::= "a")", "root");
    auto * same = llama_sampler_init_grammar(vocab, R"(root ::= "a")", "root");
    auto * different = llama_sampler_init_grammar(vocab, R"(root ::= "b")", "root");
    if (!first || !same || !different) return 7;
    for (int i = 0; i < n; ++i) data[i] = {i, -INFINITY, 0};
    llama_token_data_array candidates{data.data(), data.size(), -1, false};
    llama_sampler_apply(first, &candidates);
    for (auto * s : {same, different}) {
        for (int i = 0; i < n; ++i) data[i] = {i, 1, 0};
        llama_sampler_apply(s, &candidates);
        for (auto item : data) std::putchar(std::isfinite(item.logit));
    }
    for (auto * s : {first, same, different}) llama_sampler_free(s);
    for (auto rule : {
            R"(root ::= "東")",
            R"(root ::= [1-9] [0-9]*)",
            R"(root ::= [^a-z]+)",
            R"(root ::= [0-9é東-鿿🦀]+)",
            R"(root ::= "é" | "🎉" | [一-龯])",
            R"(root ::= [a-z] | [^0-9])",
            R"(root ::= "東"? "京"?)",
            R"(root ::= "東京" | "xyz")",
            R"(root ::= "{" [ ]* "}")",
            R"(root ::= <[99]> | "abc")",
            R"(root ::= .+)",
            R"(root ::= "x"?)",
            R"(root ::= [A-Z] | [0-9]+ | "日本")",
    }) {
        auto * sampler = llama_sampler_init_grammar(vocab, rule, "root");
        auto * peer = llama_sampler_init_grammar(vocab, rule, "root");
        if (!sampler || !peer) return 4;
        for (int step = 0; step < 5; ++step) {
            for (int i = 0; i < n; ++i) data[i] = {i, 0, 0};
            llama_token_data_array arr{data.data(), data.size(), -1, false};
            const auto begin = clock::now();
            llama_sampler_apply(sampler, &arr);
            elapsed += clock::now() - begin;
            // A second request can have a different candidate order and
            // scores even when its grammar is at the exact same state.
            for (int i = 0; i < n; ++i) {
                other[i] = {n-1-i, i % 7 ? float(i) : -INFINITY, 0.25f};
            }
            llama_token_data_array reversed{other.data(), other.size(), -1, false};
            llama_sampler_apply(peer, &reversed);
            for (int i = 0; i < n; ++i) {
                const float expected = i % 7 && std::isfinite(data[n-1-i].logit) ? float(i) : -INFINITY;
                if (other[i].logit != expected || other[i].p != 0.25f || other[i].id != n-1-i) return 6;
            }
            int next = -1;
            for (auto item : data) {
                bool allowed = std::isfinite(item.logit);
                if (std::putchar(allowed) == EOF) return 5;
                if (allowed && !llama_vocab_is_eog(vocab, item.id)) next = item.id;
            }
            if (!step && std::strcmp(rule, R"(root ::= "東")") == 0) {
                for (auto item : data) {
                    char buf[8];
                    if (std::isfinite(item.logit) &&
                        llama_token_to_piece(vocab, item.id, buf, sizeof(buf), 0, true) == 1 &&
                        static_cast<unsigned char>(buf[0]) == 0xe6) {
                        next = item.id;
                        split = true;
                        break;
                    }
                }
            }
            if (next < 0) break;
            llama_sampler_accept(sampler, next);
            llama_sampler_accept(peer, next);
        }
        llama_sampler_free(peer);
        llama_sampler_free(sampler);
    }
    std::fprintf(stderr, "apply_ms=%.3f split_utf8=%d\n",
                 std::chrono::duration<double, std::milli>(elapsed).count(), int(split));
    llama_model_free(model);
    return std::fflush(stdout) != 0;
}
