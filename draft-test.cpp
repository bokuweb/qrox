#include "speculative.h"
#include "ngram-map.h"
#include <cassert>
#include <cstdlib>

int main() {
    common_params params;
    auto & spec = params.speculative;
    auto window_size = [&]() { return common_context_params_to_llama(params).n_rs_seq; };
    setenv("QROX_COPY_REPLAY", "1", 1);
    assert(window_size() == 0);
    spec.types.push_back(COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE);
    spec.ngram_simple.size_m = 16;
    assert(window_size() == 4);
    spec.ngram_simple.size_m = 2;
    assert(window_size() == 2);
    spec.types.push_back(COMMON_SPECULATIVE_TYPE_DRAFT_MTP);
    spec.draft.n_max = 3;
    assert(window_size() == 3);
    spec.types.pop_back();
    unsetenv("QROX_COPY_REPLAY");
    assert(window_size() == 0);

    auto draft=[](llama_tokens history) {
        return common_ngram_simple_draft({3,8},history,3);
    };
    assert(draft({}).empty());
    assert(draft({1,2,3,1,2}).empty());
    // Candidate starts at position zero. A more recent match has only two successors.
    assert(draft({1,2,3,4,5,6,1,2,3,1,2}) == llama_tokens({4,5,6,1,2,3,1,2}));
    // The earlier occurrence has the same preceding token as the suffix.
    assert(draft({7,1,2,3,4,5,6,0,1,2,3,9,8,7,1,2}) == llama_tokens({4,5,6,0,1,2,3,9}));
    assert(draft(llama_tokens(20,3)) == llama_tokens(8,3));

    qrox_copy_window window;
    auto copy = [&](unsigned accepted, int max_tokens=0) {
        llama_tokens candidate(16, 3);
        window.trim(candidate, max_tokens);
        window.feedback(accepted, 16);
        return candidate.size();
    };
    assert(copy(4)==4);
    assert(copy(8)==8);
    assert(copy(0)==16);
    assert(copy(2)==2);
    assert(copy(1,1)==1);
    assert(copy(1)==4);
    assert(copy(3)==3);
    assert(copy(6)==6);

    qrox_copy_window adaptive;
    llama_tokens tokens(31, 3);
    adaptive.trim(tokens, 20, 25);
    assert(tokens.size() == 20);
    adaptive.feedback(8, 31, 25);
    adaptive.trim(tokens, 20, 25);
    assert(tokens.size() >= 8 && tokens.size() < 20);
    adaptive.feedback(0, 31, 25);
    adaptive = {};
    tokens.resize(31);
    adaptive.trim(tokens, 20, 25);
    assert(tokens.size() == 20);

    qrox_copy_window online;
    tokens.resize(15);
    online.trim(tokens, 10, 25, true);
    assert(tokens.size() == 10);
    online.feedback(0, 15, 25);
    for (int i = 0; i < 8; ++i) {
        tokens.resize(15);
        online.trim(tokens, 10, 120, true);
        assert(tokens.size() == size_t(i == 7));
        online.feedback(0, 15, 120);
    }

    const char * fixture = std::getenv("QROX_TEST_VOCAB");
    if (!fixture) return 0;
    auto model_params = llama_model_default_params();
    model_params.vocab_only = true;
    auto * model = llama_model_load_from_file(fixture, model_params);
    assert(model);
    setenv("QROX_NANO_COPY", "1", 1);
    setenv("QROX_NANO_CONSENSUS", "sequence", 1);
    setenv("QROX_NANO_RAGGED", "1", 1);
    setenv("QROX_NANO_ALIGN", "cap8", 1);
    unsetenv("QROX_ADAPT_COPY");
    spec.ngram_simple.size_m = 30;
    for (int scenario = 0; scenario < 7; ++scenario) {
        setenv("QROX_NANO_QUOTE_BATCH", scenario ? "1" : "0", 1);
        auto * state = common_speculative_init(spec, 8);
        assert(state);
        llama_tokens history[8], result[8];
        for (int i = 0; i < 8; ++i) {
            auto & dp = common_speculative_get_draft_params(state, i);
            for (int j = 0; j < 200; ++j) history[i].push_back(10000+j);
            for (int j = 0; j < 96; ++j) history[i].push_back(10000+i+j);
            if ((scenario == 2 || scenario == 5) && i == 7) history[i][200]++;
            if ((scenario == 3 || scenario == 6) && i == 7) dp.n_max = 22;
            dp.drafting = scenario < 4 || i == 7;
            dp.prompt = &history[i];
            dp.id_last = 10096+i;
            dp.qrox_input_size = 200;
            dp.qrox_vocab = llama_model_get_vocab(model);
            dp.result = &result[i];
        }
        common_speculative_draft(state);
        for (int i = 0; i < 8; ++i) {
            if (scenario >= 4 && i != 7) {
                assert(result[i].empty());
                continue;
            }
            assert(result[i].size() == (scenario == 1 || scenario == 4 ? 23 : 16));
            for (size_t j = 0; j < result[i].size(); ++j) assert(result[i][j] == 10097+i+int(j));
        }
        common_speculative_free(state);
    }
    llama_model_free(model);
}
