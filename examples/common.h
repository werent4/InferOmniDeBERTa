#pragma once
#include "omnideberta.h"
#include <cstdio>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

// set by examples/CMakeLists.txt
#ifndef OMNI_ASSETS_DIR
#define OMNI_ASSETS_DIR "examples/assets"
#endif

// search: the prompts of the checkpoint (config_sentence_transformers.json) go into the texts of the queries and
// the documents; without them the embeddings are raw and search is worse
inline const std::string QUERY_PROMPT = "task: search result | query: ";
inline const std::string DOCUMENT_PROMPT = "title: none | text: ";

inline omni::Device parseDevice(const std::string& deviceStr) {
    if (deviceStr == "cuda" || deviceStr == "CUDA") return omni::Device::CUDA;
    if (deviceStr == "cpu"  || deviceStr == "CPU")  return omni::Device::CPU;
    if (deviceStr == "blas" || deviceStr == "BLAS") return omni::Device::BLAS;
    if (deviceStr == "metal" || deviceStr == "METAL") return omni::Device::METAL;
    throw std::invalid_argument("Unknown device: " + deviceStr + ". Use 'cpu', 'cuda', 'blas' or 'metal'.");
}

// takes "<name> <value>" out of the arguments; fallback without it
inline std::string takeOption(int& argc, char** argv, const std::string& name, const std::string& fallback) {
    std::string value = fallback;
    int kept = 1;
    for (int i = 1; i < argc; i++) {
        if (name == argv[i] && i + 1 < argc) {
            value = argv[++i];
            continue;
        }
        argv[kept++] = argv[i];
    }
    argc = kept;
    return value;
}

// takes the flag <name> out of the arguments; whether it was there
inline bool takeFlag(int& argc, char** argv, const std::string& name) {
    bool found = false;
    int kept = 1;
    for (int i = 1; i < argc; i++) {
        if (name == argv[i]) {
            found = true;
            continue;
        }
        argv[kept++] = argv[i];
    }
    argc = kept;
    return found;
}

// "text,image" -> { TEXT, IMAGE }
inline std::vector<omni::Modality> parseModalities(const std::string& list) {
    std::vector<omni::Modality> modalities;
    std::stringstream stream(list);
    std::string name;
    while (std::getline(stream, name, ',')) {
        if (name == "text") modalities.push_back(omni::Modality::TEXT);
        else if (name == "image") modalities.push_back(omni::Modality::IMAGE);
        else if (name == "audio") modalities.push_back(omni::Modality::AUDIO);
        else throw std::invalid_argument("Unknown modality: " + name);
    }
    return modalities;
}

inline omni::Image redImage() {
    omni::Image image;
    image.width = 320;
    image.height = 240;
    image.channels = 3;
    image.pixels.assign((size_t)image.width * image.height * image.channels, 0);
    for (size_t i = 0; i < image.pixels.size(); i += 3)
        image.pixels[i] = 255;
    return image;
}

// texts as a Python list
inline std::string textsToString(const std::vector<std::string>& texts) {
    std::string out = "[";
    for (size_t b = 0; b < texts.size(); b++)
        out += (b ? ", '" : "'") + texts[b] + "'";
    return out + "]";
}

// a x b^T of the embeddings (cosine similarities)
inline std::string similaritiesToString(const std::vector<std::vector<float>>& a, const std::vector<std::vector<float>>& b,
                                        const char* row_separator = ", ") {
    std::string out = "[";
    char value[32];
    for (size_t i = 0; i < a.size(); i++) {
        out += i ? std::string(row_separator) + "[" : "[";
        for (size_t j = 0; j < b.size(); j++) {
            snprintf(value, sizeof(value), "%s%.4f", j ? ", " : "", omni::similarity(a[i], b[j]));
            out += value;
        }
        out += "]";
    }
    return out + "]";
}
