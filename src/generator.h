#pragma once
#include "config.h"
#include "types.h"
#include <string>
#include <vector>

namespace omni {

class Runtime;

// HF OmniDebertaGenerationMixin.generate: mask-predict generation of descriptions and transcripts. The preprocessor puts
// [MASK] slots before the final [SEP]; every forward pass fixes the most confident slots (left to right in blocks) until
// the text ends with [SEP]
class Generator {
public:
    Generator(
        const GenerationConfig& config,
        std::vector<int32_t> word_keys,
        int mask_token_id,
        int blank_token_id,
        int eos_token_id,
        int pad_token_id,
        int bos_token_id,
        int image_token_id,
        int boa_token_id,
        int patches_per_image
    );

    // prompt: the preprocessor output, every sequence ending with its slots and [SEP] (generation_start: the first slot) ->
    // "sequences" [batch, width]: the generated ids (as floats, without the prompt and the final [SEP], padded with [PAD]),
    // "scores" [batch, width]: the probability of every generated token when it was fixed
    Outputs generate(Runtime& runtime, const InferInput& prompt) const;

    // HF word_keys (exported by scripts/convert.py): per token, an id of its word ignoring case and the leading ▁;
    // -1 with fewer than two letters or digits
    static std::vector<int32_t> loadWordKeys(const std::string& path);

private:
    struct Row {
        std::vector<int32_t> ids;   // prompt, the slots, [SEP]
        int start;                  // first slot
        std::vector<float> probs;   // of every slot
        bool audio;
        size_t image_begin, image_end, clip_begin, clip_end; // its media in the prompt
    };

    // one pass for one sequence: fixes (or removes) its most confident open slots; logits[k]: of its k-th competing slot
    void step(Row& row, const std::vector<const float*>& logits, size_t vocab) const;
    int32_t key(int32_t token) const { return token >= 0 && (size_t)token < m_wordKeys.size() ? m_wordKeys[token] : -1; }
    bool repeats(const std::vector<int32_t>& ids, int position, int32_t token) const;
    bool banned(int32_t token) const;

    GenerationConfig m_config;
    std::vector<int32_t> m_wordKeys;
    int m_maskTokenId;
    int m_blankTokenId;
    int m_eosTokenId;
    int m_padTokenId;
    int m_bosTokenId;
    int m_imageTokenId;
    int m_boaTokenId;
    int m_patchesPerImage;
};

} // namespace omni
