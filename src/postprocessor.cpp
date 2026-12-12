#include "postprocessor.h"
#include <stdexcept>
#include <cstdint>

namespace omni {

Postprocessor::Postprocessor(std::shared_ptr<Tokenizer> tokenizer)
    : m_tokenizer(std::move(tokenizer))
{
    m_padTokenId = m_tokenizer->TokenToId("[PAD]");
    if (m_padTokenId < 0) {
        throw std::runtime_error("Postprocessor: token [PAD] is not in the tokenizer");
    }
}

Results Postprocessor::run(const Outputs& results, const Input& input, float threshold)
{
    Results output;
    output.samples.resize(input.samples.size());

    switch (input.task) {
        case Task::EMBED:
            postProcessEmbed(results, output);
            break;
        case Task::SEGMENT:
            postProcessSegment(results, output, threshold);
            break;
        case Task::DESCRIBE:
        case Task::TRANSCRIBE:
            postProcessGeneration(results, output);
            break;
        default:
            throw std::runtime_error("Postprocessor: unsupported task type");
    }
    return output;
}

void Postprocessor::postProcessEmbed(const Outputs& results, Results& output)
{
    const Tensor& pooled = results.get("pooler_output"); // [1, 1, batch, hidden]
    const size_t hidden = pooled.shape.back();
    for (size_t b = 0; b < output.samples.size(); b++) {
        auto begin = pooled.data.begin() + b * hidden;
        output.samples[b].embedding.assign(begin, begin + hidden);
    }
}

void Postprocessor::postProcessSegment(const Outputs& results, Results& output, float threshold)
{
    const Tensor& logits = results.get("logits"); // [1, 1, batch, patches]
    const size_t patches = logits.shape.back();
    const auto boxes = results.tensors.find("pred_boxes"); // [1, batch, patches, 4], only with segment_box_head
    for (size_t b = 0; b < output.samples.size(); b++) {
        Result& sample = output.samples[b];
        auto begin = logits.data.begin() + b * patches;
        sample.segment_logits.assign(begin, begin + patches);
        sample.segment_mask.resize(patches);
        for (size_t p = 0; p < patches; p++)
            sample.segment_mask[p] = sample.segment_logits[p] > threshold;

        if (boxes != results.tensors.end()) {
            auto box_begin = boxes->second.data.begin() + b * patches * 4;
            sample.segment_boxes.assign(box_begin, box_begin + patches * 4);
        }
    }
}

void Postprocessor::postProcessGeneration(const Outputs& results, Results& output)
{
    const Tensor& sequences = results.get("sequences"); // [1, 1, batch, width]
    const size_t width = sequences.shape.back();
    for (size_t b = 0; b < output.samples.size(); b++) {
        std::vector<int32_t> ids;
        for (size_t i = 0; i < width; i++) {
            const int32_t id = (int32_t)sequences.data[b * width + i];
            if (id != m_padTokenId) ids.push_back(id);
        }
        output.samples[b].text = m_tokenizer->Decode(ids, true);
    }
}

} // namespace omni
