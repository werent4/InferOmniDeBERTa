#include "common.h"
#include <iostream>

int main(int argc, char* argv[]) {
    if (argc < 2) {
        std::cerr << "Usage: transcribe_example <model.gguf> [device=cpu|cuda|blas|metal] [assets_dir=" OMNI_ASSETS_DIR "] [modalities=text,image,audio]\n";
        return 1;
    }

    omni::Options options;
    options.device = (argc >= 3) ? parseDevice(argv[2]) : omni::Device::CPU;
    const std::string assets_dir = (argc >= 4) ? argv[3] : OMNI_ASSETS_DIR;
    options.modalities = (argc >= 5) ? parseModalities(argv[4]) : std::vector<omni::Modality>{};

    omni::Model model = omni::Model::load(argv[1], options);
    if (!model.supports(omni::Task::TRANSCRIBE)) {
        std::cerr << "this checkpoint cannot transcribe (no LM head or generation_config.json)\n";
        return 1;
    }

    std::vector<std::string> texts = model.transcribeBatch({
        omni::loadWav(assets_dir + "/speech.wav"),
        omni::loadWav(assets_dir + "/supervisor.wav")
    });
    std::cout << textsToString(texts) << "\n";
    return 0;
}
