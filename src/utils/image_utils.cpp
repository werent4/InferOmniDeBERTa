#include <string>
#include <stdexcept>
#include <algorithm>
#include <cmath>

#include "image_utils.h"

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#define STBI_ONLY_JPEG
#include "stb_image.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

namespace omni {

// Port of Pillow's Resample.c (8 bits per channel).
// Coefficients are fixed point with PIL_PRECISION_BITS; both passes round and clip to uint8.
#define PIL_PRECISION_BITS (32 - 8 - 2)

struct pil_filter {
    double (*filter)(double);
    double support;
};

static double pil_sinc_filter(double x) {
    if (x == 0.0) return 1.0;
    x = x * M_PI;
    return std::sin(x) / x;
}

static double pil_lanczos_filter(double x) {
    // truncated sinc
    if (-3.0 <= x && x < 3.0) return pil_sinc_filter(x) * pil_sinc_filter(x / 3);
    return 0.0;
}

static uint8_t pil_clip8(int in) {
    return (uint8_t)std::clamp(in >> PIL_PRECISION_BITS, 0, 255);
}

// bounds: [first input pixel, number of input pixels] per output pixel; kk: [out_size, ksize] fixed point weights
static int pil_precompute_coeffs(int in_size, int out_size, const pil_filter& filter, std::vector<int>& bounds, std::vector<int>& kk) {
    const double scale = (double)in_size / out_size;
    const double filterscale = scale < 1.0 ? 1.0 : scale;
    const double support = filter.support * filterscale;
    const int ksize = (int)std::ceil(support) * 2 + 1;

    std::vector<double> prekk((size_t)out_size * ksize, 0.0);
    bounds.assign((size_t)out_size * 2, 0);
    for (int xx = 0; xx < out_size; xx++) {
        const double center = (xx + 0.5) * scale;
        const double ss = 1.0 / filterscale;
        double ww = 0.0;

        int xmin = (int)(center - support + 0.5);
        if (xmin < 0) xmin = 0;
        int xmax = (int)(center + support + 0.5);
        if (xmax > in_size) xmax = in_size;
        xmax -= xmin;

        double* k = &prekk[(size_t)xx * ksize];
        for (int x = 0; x < xmax; x++) {
            double w = filter.filter((x + xmin - center + 0.5) * ss);
            k[x] = w;
            ww += w;
        }
        for (int x = 0; x < xmax; x++) {
            if (ww != 0.0) k[x] /= ww;
        }
        bounds[xx * 2 + 0] = xmin;
        bounds[xx * 2 + 1] = xmax;
    }

    kk.resize(prekk.size());
    for (size_t i = 0; i < prekk.size(); i++) {
        kk[i] = prekk[i] < 0 ? (int)(-0.5 + prekk[i] * (1 << PIL_PRECISION_BITS))
                             : (int)(0.5 + prekk[i] * (1 << PIL_PRECISION_BITS));
    }
    return ksize;
}

// HWC uint8 -> HWC uint8, width in_w -> out_w
static std::vector<uint8_t> pil_resample_horizontal(const std::vector<uint8_t>& in, int in_w, int h, int channels, int out_w, const pil_filter& filter) {
    std::vector<int> bounds, kk;
    const int ksize = pil_precompute_coeffs(in_w, out_w, filter, bounds, kk);

    std::vector<uint8_t> out((size_t)out_w * h * channels);
    for (int y = 0; y < h; y++) {
        for (int xx = 0; xx < out_w; xx++) {
            const int xmin = bounds[xx * 2 + 0];
            const int xmax = bounds[xx * 2 + 1];
            const int* k = &kk[(size_t)xx * ksize];
            for (int c = 0; c < channels; c++) {
                int ss = 1 << (PIL_PRECISION_BITS - 1);
                for (int x = 0; x < xmax; x++)
                    ss += in[((size_t)y * in_w + x + xmin) * channels + c] * k[x];
                out[((size_t)y * out_w + xx) * channels + c] = pil_clip8(ss);
            }
        }
    }
    return out;
}

// HWC uint8 -> HWC uint8, height in_h -> out_h
static std::vector<uint8_t> pil_resample_vertical(const std::vector<uint8_t>& in, int w, int in_h, int channels, int out_h, const pil_filter& filter) {
    std::vector<int> bounds, kk;
    const int ksize = pil_precompute_coeffs(in_h, out_h, filter, bounds, kk);

    std::vector<uint8_t> out((size_t)w * out_h * channels);
    for (int yy = 0; yy < out_h; yy++) {
        const int ymin = bounds[yy * 2 + 0];
        const int ymax = bounds[yy * 2 + 1];
        const int* k = &kk[(size_t)yy * ksize];
        for (int x = 0; x < w; x++) {
            for (int c = 0; c < channels; c++) {
                int ss = 1 << (PIL_PRECISION_BITS - 1);
                for (int y = 0; y < ymax; y++)
                    ss += in[((size_t)(y + ymin) * w + x) * channels + c] * k[y];
                out[((size_t)yy * w + x) * channels + c] = pil_clip8(ss);
            }
        }
    }
    return out;
}

Image ImageUtils::loadImage(const std::string& path)
{
    int width = 0, height = 0, channels = 0;
    // desired_channels 0: keep the channels of the file
    uint8_t* data = stbi_load(path.c_str(), &width, &height, &channels, 0);
    if (!data) {
        const char* reason = stbi_failure_reason();
        throw std::runtime_error("ImageUtils::loadImage: cannot load " + path + ": " + (reason ? reason : "unknown error"));
    }
    if (channels != 1 && channels != 3 && channels != 4) {
        stbi_image_free(data);
        throw std::runtime_error("ImageUtils::loadImage: expected 1, 3 or 4 channels, got " + std::to_string(channels) + " in " + path);
    }

    Image image;
    image.width = width;
    image.height = height;
    image.channels = channels;
    image.pixels.assign(data, data + (size_t)width * height * channels);
    stbi_image_free(data);
    return image;
}

std::vector<uint8_t> ImageUtils::convertToRgb(const Image& image)
{
    // np.round in convert_to_rgb rounds half to even, as nearbyint does
    const size_t num_pixels = (size_t)image.width * image.height;
    if (image.channels == 3) return image.pixels;
    if (image.channels != 1 && image.channels != 4) {
        throw std::invalid_argument("ImageUtils::convertToRgb: expected 1, 3 or 4 channels, got " + std::to_string(image.channels));
    }

    std::vector<uint8_t> rgb(num_pixels * 3);
    for (size_t i = 0; i < num_pixels; i++) {
        if (image.channels == 1) {
            rgb[i * 3 + 0] = rgb[i * 3 + 1] = rgb[i * 3 + 2] = image.pixels[i];
            continue;
        }
        const double alpha = image.pixels[i * 4 + 3] / 255.0;
        for (int c = 0; c < 3; c++) {
            double composite = alpha * image.pixels[i * 4 + c] + (1.0 - alpha) * 255.0;
            rgb[i * 3 + c] = (uint8_t)std::nearbyint(composite);
        }
    }
    return rgb;
}

std::vector<uint8_t> ImageUtils::resizePil(
    const std::vector<uint8_t>& pixels,
    int width,
    int height,
    int channels,
    int out_width,
    int out_height,
    imageResample resample
)
{
    pil_filter filter;
    switch (resample) {
        case imageResample::LANCZOS:
            filter = {pil_lanczos_filter, 3.0};
            break;
        default:
            throw std::invalid_argument("ImageUtils::resizePil: resample " + to_string(resample) + " is not implemented yet");
    }

    // as Pillow: horizontal pass, then vertical pass; a pass is skipped when its size does not change
    std::vector<uint8_t> out = pixels;
    if (out_width != width) {
        out = pil_resample_horizontal(out, width, height, channels, out_width, filter);
        width = out_width;
    }
    if (out_height != height) {
        out = pil_resample_vertical(out, width, height, channels, out_height, filter);
    }
    return out;
}

} // namespace omni
