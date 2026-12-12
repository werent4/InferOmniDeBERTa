#include "common.h"
#include <iostream>

int main(int argc, char* argv[]) {
    const omni::FType ftype = takeFType(argc, argv);
    if (argc < 2) {
        std::cerr << "Usage: mixed_batch_example <model_path> [device=cpu|cuda|blas] [assets_dir=" OMNI_ASSETS_DIR "] [modalities=text,image,audio] [--ftype fp32|fp16|q8_0]\n";
        return 1;
    }

    omni::Options options;
    options.ftype = ftype;
    options.device = (argc >= 3) ? parseDevice(argv[2]) : omni::Device::CPU;
    const std::string assets_dir = (argc >= 4) ? argv[3] : OMNI_ASSETS_DIR;
    options.modalities = (argc >= 5) ? parseModalities(argv[4]) : std::vector<omni::Modality>{};

    omni::Model model = omni::Model::load(argv[1], options);

    omni::Image cats = omni::loadImage(assets_dir + "/cats.png");
    omni::Audio speech = omni::loadWav(assets_dir + "/speech.wav");

    auto queries = model.embedBatch({"cats on a blanket", "a man giving a speech", "a city council meeting"});

    // one batch of documents of any modality, the parts of every sample in order
    auto documents = model.embedBatch({
        cats,
        {cats, "Two cats are sleeping."},
        speech,
        "The council voted to add three new bus lines.",
        {"Look at this", cats, "and listen to this", speech}
    });

    std::cout << similaritiesToString(queries, documents, ",\n ") << "\n";
    return 0;
}
