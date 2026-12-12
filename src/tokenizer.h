#pragma once
#include "tokenizers_c.h"
#include <string>
#include <vector>

namespace omni {

class Tokenizer {
public:
    explicit Tokenizer(const std::string& json_blob)
        : m_handle(tokenizers_new_from_str(json_blob.data(), json_blob.size())) {}

    ~Tokenizer() { tokenizers_free(m_handle); }

    std::vector<std::vector<int32_t>> EncodeBatch(const std::vector<std::string>& texts, bool add_special_tokens) {
        std::vector<const char*> ptrs;
        std::vector<size_t> lens;
        for (const auto& t : texts) { ptrs.push_back(t.data()); lens.push_back(t.size()); }

        std::vector<TokenizerEncodeResult> results(texts.size());
        tokenizers_encode_batch(m_handle, ptrs.data(), lens.data(), texts.size(), add_special_tokens, results.data());

        std::vector<std::vector<int32_t>> out;
        for (size_t i = 0; i < texts.size(); ++i)
            out.emplace_back(results[i].token_ids, results[i].token_ids + results[i].len);

        tokenizers_free_encode_results(results.data(), results.size());
        return out;
    }

    std::vector<int32_t> Encode(const std::string& text, bool add_special_tokens) {
        TokenizerEncodeResult res{};
        tokenizers_encode(m_handle, text.data(), text.size(), add_special_tokens, &res);
        std::vector<int32_t> ids(res.token_ids, res.token_ids + res.len);
        tokenizers_free_encode_results(&res, 1);
        return ids;
    }

    std::string Decode(const std::vector<int32_t>& ids, bool skip_special_tokens) {
        tokenizers_decode(m_handle, reinterpret_cast<const uint32_t*>(ids.data()), ids.size(), skip_special_tokens);
        const char* data = nullptr;
        size_t len = 0;
        tokenizers_get_decode_str(m_handle, &data, &len);
        return std::string(data, len);
    }

    int32_t TokenToId(const std::string& token) {
        int32_t id = -1;
        tokenizers_token_to_id(m_handle, token.data(), token.size(), &id);
        return id;
    }

private:
    TokenizerHandle m_handle;
};

} // namespace omni
