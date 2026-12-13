#include "common.h"
#include <iostream>

int main(int argc, char* argv[]) {
    const omni::FType ftype = takeFType(argc, argv);
    const bool quiet = takeFlag(argc, argv, "--quiet");
    if (argc < 2) {
        std::cerr << "Usage: embeddings_example <model_path> [device=cpu|cuda|blas] [modalities=text,image,audio] [--ftype fp32|fp16|q8_0] [--quiet]\n";
        return 1;
    }

    // --quiet: no messages of the library and of ggml, only the results
    if (quiet) omni::setLogCallback([](omni::LogLevel, const std::string&) {});

    omni::Options options;
    options.ftype = ftype;
    options.device = (argc >= 3) ? parseDevice(argv[2]) : omni::Device::CPU;
    options.modalities = (argc >= 4) ? parseModalities(argv[3]) : std::vector<omni::Modality>{};

    omni::Model model = omni::Model::load(argv[1], options);

    omni::Audio silence;
    silence.sampling_rate = 16000;
    silence.waveform.assign(16000, 0.0f);

    std::vector<std::vector<float>> texts = model.embedBatch({"a red square", "silence"});
    std::vector<float> image = model.embed(redImage());
    std::vector<float> clip = model.embed(silence);

    std::cout << similaritiesToString(texts, {image}) << " " << similaritiesToString(texts, {clip}) << "\n";
    return 0;
}
