#include "common.h"
#include <iostream>
#include <iomanip>

int main(int argc, char* argv[]) {
    const omni::FType ftype = takeFType(argc, argv);
    if (argc < 2) {
        std::cerr << "Usage: mlm_example <model_path> [device=cpu|cuda|blas] [modalities=text,image,audio] [--ftype fp32|fp16|q8_0]\n";
        return 1;
    }

    omni::Options options;
    options.ftype = ftype;
    options.device = (argc >= 3) ? parseDevice(argv[2]) : omni::Device::CPU;
    options.modalities = (argc >= 4) ? parseModalities(argv[3]) : std::vector<omni::Modality>{};

    omni::Model model = omni::Model::load(argv[1], options);
    if (!model.supportsFillMask()) {
        std::cerr << "this checkpoint has no LM head\n";
        return 1;
    }

    // one list of words per [MASK], in order
    auto masks = model.fillMask({redImage(), "The square is [MASK]."});

    std::cout << std::fixed << std::setprecision(4);
    for (const auto& words : masks) {
        for (const omni::Prediction& word : words)
            std::cout << word.token << " " << word.score << "\n";
    }
    return 0;
}
