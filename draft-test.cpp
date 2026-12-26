#include "ngram-map.h"
#include <cassert>

int main() {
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
}
