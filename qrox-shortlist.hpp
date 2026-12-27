#pragma once
#include "ggml.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

enum class qrox_priority { kana, merged_han, japanese, code };

template<class Piece>
static void qrox_select_tokens(int32_t * index, int64_t count, int32_t total, int32_t low, Piece piece_for,
                               const std::vector<int32_t> & prompt = {}, qrox_priority mode = qrox_priority::kana) {
    GGML_ASSERT(count > 0 && count <= total);
    // Reserve low IDs, then the most recent unique prompt tokens. Never use target outputs.
    GGML_ASSERT(low >= 0 && low <= count);
    std::vector<bool> reserved(total, false);
    int64_t n = 0;
    for (int32_t id = 0; id < low; ++id) index[n++] = id;
    for (auto it = prompt.rbegin(); it != prompt.rend() && n < count; ++it) {
        const int32_t id = *it;
        if (id < low || id >= total || reserved[id]) continue;
        reserved[id] = true;
        index[n++] = id;
    }
    // After kana, ctx16 considers single Han and compounds together in token ID order.
    std::vector<int32_t> groups[5];
    for (int32_t id = low; id < total && n < count; ++id) {
        if (reserved[id]) continue;
        const auto & piece = piece_for(id);
        if (mode == qrox_priority::code) {
            const bool ascii = !piece.empty() && std::all_of(piece.begin(), piece.end(), [](unsigned char c) {
                return (c >= 32 && c <= 126) || c == 9 || c == 10 || c == 13;
            });
            const bool syntax = ascii && id < 65536 && piece.size() <= 8 &&
                piece.find_first_of("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789") == std::string::npos;
            const bool identifier = ascii && id < 65536 && piece.size() <= 16 && piece.find_first_of("_.:([") == 0;
            groups[syntax ? 0 : identifier ? 1 : ascii ? 2 : 3].push_back(id);
            continue;
        }
        bool kana = false, han = false, wide = false;
        for (size_t j = 0; j+2 < piece.size(); ++j) {
            const auto * u = reinterpret_cast<const unsigned char *>(piece.data()+j);
            if ((u[0]&0xf0) != 0xe0 || (u[1]&0xc0) != 0x80 || (u[2]&0xc0) != 0x80) continue;
            int cp = ((u[0]&15)<<12) | ((u[1]&63)<<6) | (u[2]&63);
            kana |= cp >= 0x3000 && cp <= 0x30ff;
            wide |= cp >= 0xff01 && cp <= 0xff60;
            han |= cp >= 0x4e00 && cp <= 0x9fff;
        }
        int priority = kana ? 0 : !han ? 3 : (mode == qrox_priority::merged_han || piece.size() == 3) ? 1 : 2;
        if (mode == qrox_priority::japanese) {
            // Qwen4 has a separate multilingual tail after the large Chinese block.
            const auto start = piece.find_first_not_of(' ');
            const bool acronym = id < 16384 && start != std::string::npos && piece.size()-start >= 2 &&
                piece.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZ", start) == std::string::npos;
            priority = kana || wide ? 0 : han && id >= 150000 ? 1 : acronym ? 2 : han ? 3 : 4;
        }
        groups[priority].push_back(id);
    }
    for (auto & group : groups) {
        for (auto id : group) {
            if (n == count) break;
            index[n++] = id;
        }
    }
    GGML_ASSERT(n == count);
    std::sort(index, index+n);
}

// ggml_set_rows takes one contiguous row per retained ID. Restore the standard
// [vocabulary, tokens] layout for the existing full-vocabulary sampler.
static ggml_tensor * qrox_expand_scores(ggml_context * ctx0, ggml_tensor * scores,
                                         ggml_tensor * ids, int64_t total) {
    auto * full = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, scores->ne[1], total);
    full = ggml_fill_inplace(ctx0, full, -INFINITY);
    auto * by_id = ggml_set_rows(ctx0, full, ggml_cont(ctx0, ggml_transpose(ctx0, scores)), ids);
    return ggml_cont(ctx0, ggml_transpose(ctx0, by_id));
}
