#pragma once

#include <vector>
#include <complex>
#include <string>
#include "types.h"

namespace omni {

// in double, as transformers computes them (its feature extractors cast them to float32 afterwards)
class AudioUtils
{
public:
    static std::vector<double> hannWindow(int length, bool periodic);

    // mel_filter_bank(num_frequency_bins, num_mel_filters, min_frequency, max_frequency, sampling_rate, norm=None, mel_scale="htk")
    // -> [num_frequency_bins, num_mel_filters]
    static std::vector<double> melFilterBankHtk(
        int num_frequency_bins,
        int num_mel_filters,
        double min_frequency,
        double max_frequency,
        int sampling_rate
    );

    // exp(-2 pi i k / n) for k < n / 2; n must be a power of two
    static std::vector<std::complex<double>> fftTwiddles(int n);

    // in-place iterative radix-2 FFT of data (size n, a power of two) with fftTwiddles(n)
    static void fftRadix2(std::vector<std::complex<double>>& data, const std::vector<std::complex<double>>& twiddles);

    // mono 16-bit PCM RIFF/WAVE file; samples in float: int16 / 32768, as numpy int16 -> float32 / 32768
    static Audio loadWav(const std::string& path);
};

} // namespace omni
