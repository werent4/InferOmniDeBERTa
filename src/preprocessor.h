#pragma once
#include "config.h"
#include "tokenizer.h"
#include "types.h"
#include <memory>
#include <complex>
#include <utility>

namespace omni {

class ImageProcessor
{
public:
    explicit ImageProcessor(
        bool do_convert_rgb,
        bool do_resize,
        bool do_rescale,
        bool do_normalize,
        int height,
        int width,
        imageResample resample,
        float rescale_factor,
        const std::vector<float>& image_mean,
        const std::vector<float>& image_std
    );

    std::vector<float> run(const Image& image); // [channels, height, width]

protected:
    bool m_doConvertRgb;
    bool m_doResize;
    bool m_doRescale;
    bool m_doNormalize;
    int m_height;
    int m_width;
    imageResample m_resample;
    float m_rescaleFactor;
    std::vector<float> m_imageMean;
    std::vector<float> m_imageStd;
};


class AudioProcessor
{
public:
    explicit AudioProcessor(
        int feature_size,
        int sampling_rate,
        int frame_length,
        int hop_length,
        int fft_length,
        float max_frequency,
        float mel_floor
    );

    std::vector<float> run(const Audio& audio); // [num_frames, num_mel_bins], real frames only

    int numFrames(size_t num_samples) const;       // real frames of a waveform of num_samples samples
    size_t samplesForFrames(int num_frames) const; // fewest samples that make num_frames real frames

protected:
    int m_featureSize;
    int m_samplingRate;
    int m_frameLength;
    int m_hopLength;
    int m_fftLength;
    float m_maxFrequency;
    float m_melFloor;

    std::vector<double> m_window;                   // [frame_length], periodic Hann
    std::vector<double> m_melFilters;               // [fft_length / 2 + 1, feature_size], HTK, no norm
    std::vector<std::pair<int, int>> m_melBins;     // [feature_size], the bins [first, last) with a non-zero weight
    std::vector<std::complex<double>> m_twiddles;     // [fft_length / 2]
    std::vector<std::complex<double>> m_halfTwiddles; // [fft_length / 4]
};


class Preprocessor
{
public:
    explicit Preprocessor(
        std::shared_ptr<Tokenizer> tokenizer,
        int image_size,
        int patch_size,
        int num_channels,
        int num_mel_bins,
        float audio_padding_value,
        std::unique_ptr<ImageProcessor> image_processor,
        std::unique_ptr<AudioProcessor> audio_processor,
        std::shared_ptr<const GenerationConfig> generation_config,
        int max_position_embeddings,
        int max_length = 8192
    );

    InferInput run(const Input& input);

protected:
    int tokenToId(const std::string& token) const;
    int taskTokenId(Task task_type) const;

    std::vector<int> prepareSample(
        const std::vector<Part>& parts,
        int task_token_id,
        InferInput& output,
        std::vector<std::vector<float>>& clips
    );
    std::vector<size_t> fitAudio(const std::vector<Part>& parts);
    void appendText(const std::string& text, std::vector<int>& ids);
    void appendImage(const Image& image, std::vector<int>& ids, InferInput& output);
    void appendAudio(const Audio& audio, size_t max_samples, std::vector<int>& ids, std::vector<std::vector<float>>& clips);
    int appendSlots(std::vector<int>& ids, int last_clip_frames) const;

    static int numAudioTokens(int num_frames);

    void padInputIds(std::vector<std::vector<int>>& batch_ids, InferInput& output);
    void padInputFeatures(const std::vector<std::vector<float>>& clips, InferInput& output);

protected:
    std::shared_ptr<Tokenizer> m_tokenizer;
    int m_max_length;

    // special tokens, resolved from the tokenizer by name
    int m_padTokenId;
    int m_bosTokenId;
    int m_eosTokenId;
    int m_embedTokenId;
    int m_boiTokenId;
    int m_eoiTokenId;
    int m_boaTokenId;
    int m_eoaTokenId;
    int m_imageTokenId;
    int m_audioTokenId;
    int m_describeTokenId;
    int m_transcribeTokenId;
    int m_segmentTokenId;
    int m_maskTokenId;
    int m_imageSize;
    int m_patchSize;
    int m_numChannels;
    int m_numMelBins;
    float m_audioPaddingValue;
    std::unique_ptr<ImageProcessor> m_imageProcessor;
    std::unique_ptr<AudioProcessor> m_audioProcessor;
    std::shared_ptr<const GenerationConfig> m_generationConfig; // nullptr: no describe / transcribe
    int m_maxPositionEmbeddings;
};

} // namespace omni
