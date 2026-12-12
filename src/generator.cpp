#include "generator.h"
#include "runtime.h"
#include "cJSON.h"
#include "json_parser.h"
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <memory>
#include <numeric>
#include <stdexcept>

namespace omni {

Generator::Generator(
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
)
    : m_config(config)
    , m_wordKeys(std::move(word_keys))
    , m_maskTokenId(mask_token_id)
    , m_blankTokenId(blank_token_id)
    , m_eosTokenId(eos_token_id)
    , m_padTokenId(pad_token_id)
    , m_bosTokenId(bos_token_id)
    , m_imageTokenId(image_token_id)
    , m_boaTokenId(boa_token_id)
    , m_patchesPerImage(patches_per_image)
{
    if (m_config.m_temperature > 0)
        throw std::invalid_argument("Generator: sampling (temperature > 0) is not supported");
    if (m_config.m_tokensPerStep < 1 || m_config.m_numCandidates < 1 || m_config.m_repetitionWindow < 1)
        throw std::invalid_argument("Generator: tokens_per_step, num_candidates and repetition_window must be positive");
}

std::vector<int32_t> Generator::loadWordKeys(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("Generator: failed to open " + path + " (made by scripts/convert.py)");
    std::string blob((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    std::unique_ptr<cJSON, decltype(&cJSON_Delete)> root(cJSON_Parse(blob.c_str()), cJSON_Delete);
    if (!root) throw std::runtime_error("Generator: failed to parse JSON " + path);

    const std::vector<int> keys = JsonParser::getIntArray(root.get(), "word_keys");
    if ((int)keys.size() != JsonParser::getInt(root.get(), "vocab_size"))
        throw std::runtime_error("Generator: " + path + " has a wrong number of word keys");
    return std::vector<int32_t>(keys.begin(), keys.end());
}

bool Generator::banned(int32_t token) const {
    // the special tokens from [MASK] on are never generated, except [BLANK] (a slot too many)
    if (token == m_padTokenId || token == m_bosTokenId) return true;
    if (!m_config.m_stopAtEos && token == m_eosTokenId) return true;
    return token >= m_maskTokenId && token != m_blankTokenId;
}

bool Generator::repeats(const std::vector<int32_t>& ids, int position, int32_t token) const {
    // HF _repeats: the token at position repeats a fixed neighbor (same id, or same word ignoring case)
    for (int neighbor : { position - 1, position + 1 }) {
        if (neighbor < 0 || neighbor >= (int)ids.size()) continue;
        const int32_t other = ids[neighbor];
        if (other == m_maskTokenId || other == m_eosTokenId) continue;
        if (other == token) return true;
        if (!m_wordKeys.empty() && key(other) >= 0 && key(other) == key(token)) return true;
    }
    return false;
}

void Generator::step(Row& row, const std::vector<const float*>& logits, size_t vocab) const {
    std::vector<int32_t>& ids = row.ids;
    const int start = row.start;
    const int n_slots = (int)ids.size() - 1 - start;

    std::vector<int> open;
    int last_word = -1, first_eos = -1;
    for (int i = 0; i < n_slots; i++) {
        const int32_t token = ids[start + i];
        if (token == m_maskTokenId) open.push_back(i);
        else if (token == m_eosTokenId) { if (first_eos < 0) first_eos = i; }
        else last_word = i;
    }
    // only the leftmost block of open slots competes (semi-autoregressive order)
    const int block = row.audio ? m_config.m_blockSize : m_config.m_descriptionBlockSize;
    const size_t n_compete = block > 0 ? std::min(open.size(), (size_t)block) : open.size();
    if (logits.size() != n_compete)
        throw std::runtime_error("Generator: got logits for " + std::to_string(logits.size()) + " of "
            + std::to_string(n_compete) + " competing slots");

    const float lowest = -FLT_MAX; // torch.finfo(float32).min
    const double penalty = std::log(m_config.m_repetitionPenalty);
    const int window = m_wordKeys.empty() ? 1 : m_config.m_repetitionWindow;
    const size_t n_candidates = std::min((size_t)m_config.m_numCandidates, vocab);

    std::vector<int32_t> best(n_compete), raw(n_compete);
    std::vector<float> best_prob(n_compete);
    std::vector<float> l(vocab);
    std::vector<double> log_probs(vocab);
    std::vector<int32_t> candidates(vocab);
    for (size_t k = 0; k < n_compete; k++) {
        const int i = open[k];
        std::copy(logits[k], logits[k] + vocab, l.begin());
        for (size_t v = 0; v < vocab; v++)
            if (banned((int32_t)v)) l[v] = lowest;
        if (!row.audio && (size_t)m_blankTokenId < vocab) l[m_blankTokenId] = lowest; // [BLANK] is trained on transcripts only
        if (m_config.m_stopAtEos) {
            // one end: [SEP] only after the last fixed word, nothing but [SEP] after the first fixed [SEP]
            if (i <= last_word) l[m_eosTokenId] = lowest;
            if (first_eos >= 0 && i > first_eos)
                for (size_t v = m_eosTokenId + 1; v < vocab; v++) l[v] = lowest;
        }
        raw[k] = (int32_t)(std::max_element(l.begin(), l.end()) - l.begin());

        const float max = *std::max_element(l.begin(), l.end());
        double sum = 0.0;
        for (size_t v = 0; v < vocab; v++) sum += std::exp((double)l[v] - max);
        const double log_sum = max + std::log(sum);
        for (size_t v = 0; v < vocab; v++) log_probs[v] = (double)l[v] - log_sum;

        if (m_config.m_repetitionPenalty <= 1.0) {
            best[k] = (int32_t)(std::max_element(log_probs.begin(), log_probs.end()) - log_probs.begin());
            best_prob[k] = (float)std::exp(log_probs[best[k]]);
            continue;
        }

        // HF _choose: the num_candidates best lose log(penalty) for every fixed neighbor that is the same token
        // (distance 1) or the same word (within the window)
        std::iota(candidates.begin(), candidates.end(), 0);
        std::partial_sort(candidates.begin(), candidates.begin() + n_candidates, candidates.end(),
            [&](int32_t a, int32_t b) { return log_probs[a] > log_probs[b] || (log_probs[a] == log_probs[b] && a < b); });
        std::vector<double> values(n_candidates);
        for (size_t j = 0; j < n_candidates; j++) values[j] = log_probs[candidates[j]];

        for (int distance = -window; distance <= window; distance++) {
            if (distance == 0) continue;
            const int neighbor = start + i + distance;
            if (neighbor < 0 || neighbor >= (int)ids.size()) continue;
            const int32_t token = ids[neighbor];
            if (token == m_maskTokenId || token <= m_eosTokenId) continue; // not a fixed word
            const int32_t token_key = key(token);
            for (size_t j = 0; j < n_candidates; j++) {
                bool same = !m_wordKeys.empty() && token_key >= 0 && key(candidates[j]) == token_key;
                if (std::abs(distance) == 1) same = same || candidates[j] == token;
                if (same) values[j] -= penalty;
            }
        }
        const size_t pick = std::max_element(values.begin(), values.end()) - values.begin();
        best[k] = candidates[pick];
        best_prob[k] = (float)std::exp(values[pick]);
    }

    // the most confident competing slots (stable: ties keep the slot order); with a threshold (HF _pass), every other
    // slot of the block at least that confident is fixed in the same pass
    std::vector<size_t> chosen(n_compete);
    std::iota(chosen.begin(), chosen.end(), 0);
    std::stable_sort(chosen.begin(), chosen.end(), [&](size_t a, size_t b) { return best_prob[a] > best_prob[b]; });
    size_t n_chosen = std::min(chosen.size(), (size_t)m_config.m_tokensPerStep);
    const double threshold = row.audio ? m_config.m_threshold : m_config.m_descriptionThreshold;
    if (threshold > 0.0)
        while (n_chosen < chosen.size() && best_prob[chosen[n_chosen]] >= threshold) n_chosen++;
    chosen.resize(n_chosen);
    std::sort(chosen.begin(), chosen.end(), std::greater<size_t>()); // removals from the right first

    for (size_t k : chosen) {
        const int i = open[k];
        const bool repeated = m_config.m_dropRepeatedSlots && repeats(ids, start + i, raw[k]);
        if (best[k] == m_blankTokenId || repeated) {
            // a slot too many: remove it
            ids.erase(ids.begin() + start + i);
            row.probs.erase(row.probs.begin() + i);
        } else {
            ids[start + i] = best[k];
            row.probs[i] = best_prob[k];
        }
    }
}

Outputs Generator::generate(Runtime& runtime, const InferInput& prompt) const {
    const size_t batch = prompt.input_ids.size();
    if (batch == 0 || prompt.attention_mask.size() != batch)
        throw std::invalid_argument("Generator: the prompt has no sequences");
    if (prompt.generation_start.size() != batch)
        throw std::invalid_argument("Generator: the prompt has no slots (generation_start)");

    // the media of every sequence, in reading order
    size_t patches = 0;
    for (const auto& ids : prompt.input_ids) patches += std::count(ids.begin(), ids.end(), m_imageTokenId);
    const size_t n_images = patches / m_patchesPerImage;
    const size_t image_values = n_images ? prompt.pixel_values.size() / n_images : 0;
    const size_t n_clips = prompt.num_frames.size();
    const size_t clip_values = n_clips ? prompt.input_features.size() / n_clips : 0;

    // per sequence: its tokens, its media and its slots
    std::vector<Row> rows(batch);
    size_t image_index = 0, clip_index = 0;
    for (size_t b = 0; b < batch; b++) {
        std::vector<int32_t> ids;
        for (size_t t = 0; t < prompt.input_ids[b].size(); t++)
            if (prompt.attention_mask[b][t] == 1) ids.push_back(prompt.input_ids[b][t]);
        const int start = prompt.generation_start[b];
        if (ids.empty() || ids.back() != m_eosTokenId || start < 0 || start >= (int)ids.size())
            throw std::invalid_argument("Generator: every prompt must end with its slots and [SEP]");

        Row& row = rows[b];
        const size_t images = std::count(ids.begin(), ids.end(), m_imageTokenId) / m_patchesPerImage;
        const size_t clips = std::count(ids.begin(), ids.end(), m_boaTokenId);
        row.image_begin = image_index;
        row.image_end = image_index += images;
        row.clip_begin = clip_index;
        row.clip_end = clip_index += clips;
        if (row.image_end > n_images || row.clip_end > n_clips)
            throw std::invalid_argument("Generator: the prompt has fewer media than placeholders");

        row.ids = std::move(ids);
        row.start = start;
        row.probs.assign(row.ids.size() - 1 - start, 0.0f);
        row.audio = clips > 0;
    }

    auto unfinished = [&](const Row& row) {
        auto begin = row.ids.begin() + row.start, end = row.ids.end() - 1;
        if (std::find(begin, end, m_maskTokenId) == end) return false;
        if (!m_config.m_stopAtEos) return true;
        auto eos = std::find(begin, end, m_eosTokenId);
        return std::find(begin, eos, m_maskTokenId) != eos; // the text ends at the first [SEP]
    };
    std::vector<size_t> live;
    for (size_t b = 0; b < batch; b++)
        if (std::find(rows[b].ids.begin() + rows[b].start, rows[b].ids.end(), m_maskTokenId) != rows[b].ids.end())
            live.push_back(b);

    while (!live.empty()) {
        // the unfinished sequences with their media, padded to the longest
        InferInput input;
        input.task = prompt.task;
        size_t width = 0;
        for (size_t b : live) width = std::max(width, rows[b].ids.size());
        for (size_t b : live) {
            const Row& row = rows[b];
            std::vector<int> ids(row.ids.begin(), row.ids.end());
            std::vector<int> mask(ids.size(), 1);
            ids.resize(width, m_padTokenId);
            mask.resize(width, 0);
            input.input_ids.push_back(std::move(ids));
            input.attention_mask.push_back(std::move(mask));
            input.pixel_values.insert(input.pixel_values.end(),
                prompt.pixel_values.begin() + row.image_begin * image_values, prompt.pixel_values.begin() + row.image_end * image_values);
            input.input_features.insert(input.input_features.end(),
                prompt.input_features.begin() + row.clip_begin * clip_values, prompt.input_features.begin() + row.clip_end * clip_values);
            input.num_frames.insert(input.num_frames.end(),
                prompt.num_frames.begin() + row.clip_begin, prompt.num_frames.begin() + row.clip_end);

            // the LM head predicts only the competing slots (the leftmost block of open slots), as step uses them
            const int block = row.audio ? m_config.m_blockSize : m_config.m_descriptionBlockSize;
            std::vector<int> positions;
            for (int t = row.start; t < (int)row.ids.size() - 1 && (block <= 0 || (int)positions.size() < block); t++)
                if (row.ids[t] == m_maskTokenId) positions.push_back(t);
            input.lm_head_positions.push_back(std::move(positions));
        }

        const Outputs results = runtime.infer(input);
        const Tensor& logits = results.get("mask_logits"); // [competing slots, vocab], row by row
        const size_t vocab = logits.shape[3];
        const size_t n_rows = logits.data.size() / vocab;

        size_t mask_row = 0;
        for (size_t i = 0; i < live.size(); i++) {
            const size_t n_slots = input.lm_head_positions[i].size();
            if (mask_row + n_slots > n_rows) throw std::runtime_error("Generator: fewer mask logits than competing slots");
            std::vector<const float*> slot_logits;
            for (size_t k = 0; k < n_slots; k++)
                slot_logits.push_back(logits.data.data() + (mask_row++) * vocab);
            step(rows[live[i]], slot_logits, vocab);
        }

        std::vector<size_t> still_live;
        for (size_t b : live)
            if (unfinished(rows[b])) still_live.push_back(b);
        live = std::move(still_live);
    }

    // the generated text of every sequence: up to the first [SEP]
    std::vector<std::vector<int32_t>> texts(batch);
    std::vector<std::vector<float>> scores(batch);
    size_t width = 0;
    for (size_t b = 0; b < batch; b++) {
        const Row& row = rows[b];
        texts[b].assign(row.ids.begin() + row.start, row.ids.end() - 1);
        scores[b] = row.probs;
        if (m_config.m_stopAtEos) {
            const size_t end = std::find(texts[b].begin(), texts[b].end(), m_eosTokenId) - texts[b].begin();
            texts[b].resize(end);
            scores[b].resize(end);
        }
        width = std::max(width, texts[b].size());
    }

    Outputs out;
    Tensor& sequences = out.tensors["sequences"];
    sequences.shape = { 1, 1, (int64_t)batch, (int64_t)width };
    sequences.data.assign(batch * width, (float)m_padTokenId);
    Tensor& probabilities = out.tensors["scores"];
    probabilities.shape = sequences.shape;
    probabilities.data.assign(batch * width, 0.0f);
    for (size_t b = 0; b < batch; b++) {
        for (size_t i = 0; i < texts[b].size(); i++) {
            sequences.data[b * width + i] = (float)texts[b][i];
            probabilities.data[b * width + i] = scores[b][i];
        }
    }
    return out;
}

} // namespace omni
