#include "common.h"
#include <iostream>

int main(int argc, char* argv[]) {
    const bool quiet = takeFlag(argc, argv, "--quiet");
    if (argc < 2) {
        std::cerr << "Usage: embeddings_example <model.gguf> [device=cpu|cuda|blas] [modalities=text,image,audio] [--quiet]\n";
        return 1;
    }

    // --quiet: no messages of the library and of ggml, only the results
    if (quiet) omni::setLogCallback([](omni::LogLevel, const std::string&) {});

    omni::Options options;
    options.device = (argc >= 3) ? parseDevice(argv[2]) : omni::Device::CPU;
    options.modalities = (argc >= 4) ? parseModalities(argv[3]) : std::vector<omni::Modality>{};

    omni::Model model = omni::Model::load(argv[1], options);

    omni::Audio silence;
    silence.sampling_rate = 16000;
    silence.waveform.assign(16000, 0.0f);

    // the texts are the queries, the image and the clip what they search
    std::vector<std::vector<float>> texts = model.embedBatch({QUERY_PROMPT + "a red square", QUERY_PROMPT + "silence"});
    std::vector<float> image = model.embed(redImage());
    std::vector<float> clip = model.embed(silence);

    std::cout << similaritiesToString(texts, {image}) << " " << similaritiesToString(texts, {clip}) << "\n";
    return 0;
}
