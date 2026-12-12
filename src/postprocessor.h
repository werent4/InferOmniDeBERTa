#pragma once
#include "tokenizer.h"
#include "types.h"
#include <memory>
#include <string>

namespace omni {

class Postprocessor
{
public:
    explicit Postprocessor(std::shared_ptr<Tokenizer> tokenizer);

    // threshold: segment mask logit (0: probability 0.5); the raw outputs are left to the caller
    Results run(const Outputs& results, const Input& input, float threshold);

protected:
    void postProcessEmbed(const Outputs& results, Results& output);
    void postProcessSegment(const Outputs& results, Results& output, float threshold);
    void postProcessGeneration(const Outputs& results, Results& output);

    std::shared_ptr<Tokenizer> m_tokenizer;
    int m_padTokenId;
};

} // namespace omni
