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
}
