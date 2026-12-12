#pragma once
#include "omnideberta.h"
#include <string>
#include <stdexcept>
#include <vector>

namespace omni {

// the batch the preprocessor gives to the forward pass
struct InferInput {
    std::vector<std::vector<int>> input_ids;
    std::vector<std::vector<int>> attention_mask;

    // media
    std::vector<float> pixel_values; // [num_images, channels, height, width]
    std::vector<float> input_features; // [num_clips, max_frames, num_mel_bins]
    std::vector<int> num_frames; // real frames per clip

    std::vector<int> generation_start; // describe / transcribe: the first [MASK] slot of every sequence
    std::vector<std::vector<int>> lm_head_positions; // the tokens of every sequence the LM head predicts, empty: every [MASK]

    Task task = Task::EMBED;
};

enum class imageResample {
    LANCZOS
};

inline std::string to_string(imageResample resample) {
    switch (resample) {
        case imageResample::LANCZOS: return "LANCZOS";
        default: throw std::invalid_argument("Unknown image resample");
    }
}

// PIL resampling codes: 0 NEAREST, 1 LANCZOS, 2 BILINEAR, 3 BICUBIC, 4 BOX, 5 HAMMING
inline imageResample imageResampleFromInt(int resample) {
    if (resample == 1) return imageResample::LANCZOS;
    if (resample >= 0 && resample <= 5) throw std::invalid_argument("image resample: " + std::to_string(resample) + " is not implemented yet");
    throw std::invalid_argument("Unknown image resample: " + std::to_string(resample));
}

inline Modality modalityFromString(const std::string& str) {
    if (str == "text") return Modality::TEXT;
    if (str == "image") return Modality::IMAGE;
    if (str == "audio") return Modality::AUDIO;
    throw std::invalid_argument("Unknown modality: " + str);
}

} // namespace omni
