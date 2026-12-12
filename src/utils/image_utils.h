#pragma once

#include <vector>
#include <cstdint>
#include <string>
#include "types.h"

namespace omni {

class ImageUtils
{
public:
    static Image loadImage(const std::string& path);

    // transformers convert_to_rgb for HWC uint8 arrays: gray is repeated, alpha is blended onto white
    static std::vector<uint8_t> convertToRgb(const Image& image);

    // Pillow Image.resize of an 8-bit HWC image (port of Resample.c), as the HF PIL image processors resize
    static std::vector<uint8_t> resizePil(
        const std::vector<uint8_t>& pixels,
        int width,
        int height,
        int channels,
        int out_width,
        int out_height,
        imageResample resample
    );
};

} // namespace omni
