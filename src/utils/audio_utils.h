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

    // the spectrum [n / 2 + 1] of n real values (n a power of two, >= 4) packed as n / 2 complex values: the even
    // samples in the real parts, the odd ones in the imaginary parts; an n / 2 point fftRadix2 with half_twiddles =
    // fftTwiddles(n / 2), then the split with twiddles = fftTwiddles(n); packed is overwritten
    static void rfftRadix2(
        std::vector<std::complex<double>>& packed,
        const std::vector<std::complex<double>>& half_twiddles,
        const std::vector<std::complex<double>>& twiddles,
        std::vector<std::complex<double>>& spectrum
    );

    // mono 16-bit PCM RIFF/WAVE file; samples in float: int16 / 32768, as numpy int16 -> float32 / 32768
    static Audio loadWav(const std::string& path);
};

} // namespace omni
