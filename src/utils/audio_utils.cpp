#include <string>
#include <stdexcept>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>

#include "audio_utils.h"

namespace omni {

static double hertz_to_mel_htk(double freq) {
    return 2595.0 * std::log10(1.0 + freq / 700.0);
}

static double mel_to_hertz_htk(double mel) {
    return 700.0 * (std::pow(10.0, mel / 2595.0) - 1.0);
}

// np.linspace(start, stop, num): start + i * step, the last value set to stop exactly
static std::vector<double> linspace(double start, double stop, int num) {
    std::vector<double> values(num);
    const double step = (stop - start) / (num - 1);
    for (int i = 0; i < num; i++) values[i] = start + i * step;
    values[num - 1] = stop;
    return values;
}

std::vector<double> AudioUtils::hannWindow(int length, bool periodic)
{
    std::vector<double> window(length);
    const int denominator = periodic ? length : length - 1;
    for (int n = 0; n < length; n++)
        window[n] = denominator > 0 ? 0.5 - 0.5 * std::cos(2.0 * M_PI * n / denominator) : 1.0;
    return window;
}

std::vector<double> AudioUtils::melFilterBankHtk(
    int num_frequency_bins,
    int num_mel_filters,
    double min_frequency,
    double max_frequency,
    int sampling_rate
)
{
    // centers of the triangular filters, evenly spaced on the mel scale
    std::vector<double> filter_freqs = linspace(hertz_to_mel_htk(min_frequency), hertz_to_mel_htk(max_frequency), num_mel_filters + 2);
    for (auto& freq : filter_freqs) freq = mel_to_hertz_htk(freq);
    // frequencies of the FFT bins (sampling_rate // 2, as in transformers)
    std::vector<double> fft_freqs = linspace(0.0, (double)(sampling_rate / 2), num_frequency_bins);

    std::vector<double> filters((size_t)num_frequency_bins * num_mel_filters);
    for (int k = 0; k < num_frequency_bins; k++) {
        for (int m = 0; m < num_mel_filters; m++) {
            double down = -(filter_freqs[m] - fft_freqs[k]) / (filter_freqs[m + 1] - filter_freqs[m]);
            double up = (filter_freqs[m + 2] - fft_freqs[k]) / (filter_freqs[m + 2] - filter_freqs[m + 1]);
            filters[(size_t)k * num_mel_filters + m] = std::max(0.0, std::min(down, up));
        }
    }
    return filters;
}

std::vector<std::complex<double>> AudioUtils::fftTwiddles(int n)
{
    if (n < 2 || (n & (n - 1)) != 0) {
        throw std::invalid_argument("AudioUtils::fftTwiddles: n must be a power of two, got " + std::to_string(n));
    }
    std::vector<std::complex<double>> twiddles(n / 2);
    for (int k = 0; k < n / 2; k++)
        twiddles[k] = std::polar(1.0, -2.0 * M_PI * k / n);
    return twiddles;
}

void AudioUtils::fftRadix2(std::vector<std::complex<double>>& data, const std::vector<std::complex<double>>& twiddles)
{
    const size_t n = data.size();
    // bit reversal permutation
    for (size_t i = 1, j = 0; i < n; i++) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(data[i], data[j]);
    }
    // butterflies
    for (size_t len = 2; len <= n; len <<= 1) {
        const size_t half = len / 2;
        const size_t step = n / len;
        for (size_t i = 0; i < n; i += len) {
            for (size_t k = 0; k < half; k++) {
                std::complex<double> u = data[i + k];
                std::complex<double> v = data[i + k + half] * twiddles[k * step];
                data[i + k] = u + v;
                data[i + k + half] = u - v;
            }
        }
    }
}

// little-endian fields of a RIFF file
static uint16_t read_u16(const uint8_t* p) {
    return (uint16_t)(p[0] | (p[1] << 8));
}

static uint32_t read_u32(const uint8_t* p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

Audio AudioUtils::loadWav(const std::string& path)
{
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error("AudioUtils::loadWav: cannot open " + path);
    }
    const std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    if (bytes.size() < 12 || std::memcmp(&bytes[0], "RIFF", 4) != 0 || std::memcmp(&bytes[8], "WAVE", 4) != 0) {
        throw std::runtime_error("AudioUtils::loadWav: not a RIFF/WAVE file: " + path);
    }

    // chunks: 4-byte id, 4-byte size, data padded to an even size; "fmt " comes before "data"
    Audio audio;
    bool has_format = false;
    size_t pos = 12;
    while (pos + 8 <= bytes.size()) {
        const uint8_t* id = &bytes[pos];
        const size_t size = read_u32(&bytes[pos + 4]);
        const size_t begin = pos + 8;
        if (size > bytes.size() - begin) {
            throw std::runtime_error("AudioUtils::loadWav: truncated chunk in " + path);
        }

        if (std::memcmp(id, "fmt ", 4) == 0) {
            if (size < 16) {
                throw std::runtime_error("AudioUtils::loadWav: fmt chunk too short in " + path);
            }
            const uint16_t format = read_u16(&bytes[begin]);
            const uint16_t num_channels = read_u16(&bytes[begin + 2]);
            const uint32_t sampling_rate = read_u32(&bytes[begin + 4]);
            const uint16_t bits_per_sample = read_u16(&bytes[begin + 14]);
            if (format != 1 || bits_per_sample != 16) {
                throw std::runtime_error("AudioUtils::loadWav: expected 16-bit PCM (format 1), got format " + std::to_string(format)
                                         + " with " + std::to_string(bits_per_sample) + " bits in " + path);
            }
            if (num_channels != 1) {
                throw std::runtime_error("AudioUtils::loadWav: expected mono, got " + std::to_string(num_channels) + " channels in " + path);
            }
            audio.sampling_rate = (int)sampling_rate;
            has_format = true;
        } else if (std::memcmp(id, "data", 4) == 0) {
            if (!has_format) {
                throw std::runtime_error("AudioUtils::loadWav: data chunk before fmt chunk in " + path);
            }
            audio.waveform.resize(size / 2);
            for (size_t i = 0; i < audio.waveform.size(); i++)
                audio.waveform[i] = (int16_t)read_u16(&bytes[begin + i * 2]) / 32768.0f;
            return audio;
        }
        pos = begin + size + (size & 1);
    }
    throw std::runtime_error("AudioUtils::loadWav: no data chunk in " + path);
}

} // namespace omni
