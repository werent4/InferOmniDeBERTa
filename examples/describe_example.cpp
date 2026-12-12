#include "common.h"
#include <iostream>

int main(int argc, char* argv[]) {
    const omni::FType ftype = takeFType(argc, argv);
    if (argc < 2) {
        std::cerr << "Usage: describe_example <model_path> [device=cpu|cuda|blas] [modalities=text,image,audio] [--ftype fp32|fp16|q8_0]\n";
        return 1;
    }

    omni::Options options;
    options.ftype = ftype;
    options.device = (argc >= 3) ? parseDevice(argv[2]) : omni::Device::CPU;
    options.modalities = (argc >= 4) ? parseModalities(argv[3]) : std::vector<omni::Modality>{};

    omni::Model model = omni::Model::load(argv[1], options);
    if (!model.supports(omni::Task::DESCRIBE)) {
        std::cerr << "this checkpoint cannot describe (no LM head or generation_config.json)\n";
        return 1;
    }

    std::cout << textsToString({model.describe(redImage())}) << "\n";
    return 0;
}
