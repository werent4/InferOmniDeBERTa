#include "common.h"
#include <iostream>
#include <algorithm>
#include <filesystem>
#include <cmath>

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

void savePng(const std::string& path, const omni::Image& image) {
    if (!stbi_write_png(path.c_str(), image.width, image.height, image.channels, image.pixels.data(), image.width * image.channels))
        throw std::runtime_error("cannot write " + path);
}

// [x0, x1) x [y0, y1) in pixels, clipped to the image; the color over the pixels with alpha
void fillRect(omni::Image& image, int x0, int y0, int x1, int y1, uint8_t r, uint8_t g, uint8_t b, float alpha) {
    const uint8_t color[3] = {r, g, b};
    for (int y = std::max(y0, 0); y < std::min(y1, image.height); y++) {
        for (int x = std::max(x0, 0); x < std::min(x1, image.width); x++) {
            uint8_t* pixel = &image.pixels[((size_t)y * image.width + x) * image.channels];
            for (int c = 0; c < std::min(image.channels, 3); c++)
                pixel[c] = (uint8_t)std::lround(color[c] * alpha + pixel[c] * (1.0f - alpha));
        }
    }
}

void drawRect(omni::Image& image, int x0, int y0, int x1, int y1, uint8_t r, uint8_t g, uint8_t b, int width) {
    fillRect(image, x0, y0, x1, y0 + width, r, g, b, 1.0f);
    fillRect(image, x0, y1 - width, x1, y1, r, g, b, 1.0f);
    fillRect(image, x0, y0, x0 + width, y1, r, g, b, 1.0f);
    fillRect(image, x1 - width, y0, x1, y1, r, g, b, 1.0f);
}

int main(int argc, char* argv[]) {
    const omni::FType ftype = takeFType(argc, argv);
    if (argc < 2) {
        std::cerr << "Usage: segment_example <model_path> [device=cpu|cuda|blas] [assets_dir=" OMNI_ASSETS_DIR "] [modalities=text,image,audio] [--ftype fp32|fp16|q8_0]\n";
        return 1;
    }

    omni::Options options;
    options.ftype = ftype;
    options.device = (argc >= 3) ? parseDevice(argv[2]) : omni::Device::CPU;
    const std::string assets_dir = (argc >= 4) ? argv[3] : OMNI_ASSETS_DIR;
    options.modalities = (argc >= 5) ? parseModalities(argv[4]) : std::vector<omni::Modality>{};
    std::filesystem::create_directories(assets_dir + "/outputs");

    omni::Model model = omni::Model::load(argv[1], options);
    if (!model.supports(omni::Task::SEGMENT)) {
        std::cerr << "this checkpoint has no segmentation head\n";
        return 1;
    }

    omni::Image image = omni::loadImage(assets_dir + "/peace_hands.jpeg");
    std::vector<std::string> phrases = {"the peace hands", "the peace hand on the left"};
    std::vector<omni::Sample> samples;
    for (const auto& phrase : phrases)
        samples.push_back({image, phrase});

    // one batch; model.segment(image, phrase) for one query
    std::vector<omni::Segmentation> segmentations = model.segmentBatch(samples);

    for (size_t b = 0; b < phrases.size(); b++) {
        const omni::Segmentation& segmentation = segmentations[b];

        // the patches of the mask in red, the instance boxes in green
        const float pw = (float)image.width / segmentation.grid, ph = (float)image.height / segmentation.grid;
        omni::Image canvas = image;
        size_t masked = 0;
        for (size_t p = 0; p < segmentation.mask.size(); p++) {
            if (!segmentation.mask[p]) continue;
            const int x = (int)p % segmentation.grid, y = (int)p / segmentation.grid;
            fillRect(canvas, std::lround(x * pw), std::lround(y * ph), std::lround((x + 1) * pw), std::lround((y + 1) * ph),
                     255, 0, 0, 90 / 255.0f);
            masked++;
        }
        for (const omni::Box& box : segmentation.boxes)
            drawRect(canvas, std::lround(box.x0), std::lround(box.y0), std::lround(box.x1), std::lround(box.y1), 0, 200, 0, 2);

        std::string name = phrases[b];
        std::replace(name.begin(), name.end(), ' ', '_');
        const std::string suffix = ftype == omni::FType::FP32 ? "" : "_" + omni::to_string(ftype);
        const std::string path = assets_dir + "/outputs/peace_hands_" + name + "_cpp" + suffix + ".png";
        savePng(path, canvas);
        std::cout << "'" << phrases[b] << "': " << masked << " / " << segmentation.mask.size() << " patches, "
                  << segmentation.boxes.size() << " boxes -> " << path << "\n";
    }
    return 0;
}
