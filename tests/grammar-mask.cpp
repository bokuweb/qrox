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
        if (!sampler) return 4;
        for (int step = 0; step < 5; ++step) {
            for (int i = 0; i < n; ++i) data[i] = {i, 0, 0};
            llama_token_data_array arr{data.data(), data.size(), -1, false};
            const auto begin = clock::now();
            llama_sampler_apply(sampler, &arr);
            elapsed += clock::now() - begin;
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
        }
        llama_sampler_free(sampler);
    }
    std::fprintf(stderr, "apply_ms=%.3f split_utf8=%d\n",
                 std::chrono::duration<double, std::milli>(elapsed).count(), int(split));
    llama_model_free(model);
    return std::fflush(stdout) != 0;
}
