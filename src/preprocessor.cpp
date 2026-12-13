#include "preprocessor.h"
#include "image_utils.h"
#include "audio_utils.h"
#include <algorithm>
#include <stdexcept>
#include <cmath>
#include <cstdint>

namespace omni {

ImageProcessor::ImageProcessor(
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
)
    : m_doConvertRgb(do_convert_rgb)
    , m_doResize(do_resize)
    , m_doRescale(do_rescale)
    , m_doNormalize(do_normalize)
    , m_height(height)
    , m_width(width)
    , m_resample(resample)
    , m_rescaleFactor(rescale_factor)
    , m_imageMean(image_mean)
    , m_imageStd(image_std)
{}

std::vector<float> ImageProcessor::run(const Image& image)
{
    if (image.width <= 0 || image.height <= 0) {
        throw std::invalid_argument("ImageProcessor::run: image must have positive width and height");
    }
    if (image.channels != 1 && image.channels != 3 && image.channels != 4) {
        throw std::invalid_argument("ImageProcessor::run: expected 1, 3 or 4 channels, got " + std::to_string(image.channels));
    }
    if (image.pixels.size() != (size_t)image.width * image.height * image.channels) {
        throw std::invalid_argument("ImageProcessor::run: pixels size does not match width * height * channels");
    }

    std::vector<uint8_t> pixels;
    if (m_doConvertRgb) {
        pixels = ImageUtils::convertToRgb(image);
    } else if (image.channels == 3) {
        pixels = image.pixels;
    } else {
        throw std::invalid_argument("ImageProcessor::run: expected 3 channels when do_convert_rgb is false");
    }

    int width = image.width;
    int height = image.height;
    if (m_doResize) {
        pixels = ImageUtils::resizePil(pixels, width, height, 3, m_width, m_height, m_resample);
        width = m_width;
        height = m_height;
    }

    // HWC uint8 -> CHW float
    const size_t plane = (size_t)width * height;
    std::vector<float> pixel_values(plane * 3);
    for (int c = 0; c < 3; c++) {
        for (size_t i = 0; i < plane; i++) {
            float value = (float)pixels[i * 3 + c];
            if (m_doRescale) value = (float)((double)pixels[i * 3 + c] * (double)m_rescaleFactor);
            if (m_doNormalize) value = (value - m_imageMean[c]) / m_imageStd[c];
            pixel_values[c * plane + i] = value;
        }
    }
    return pixel_values;
}

AudioProcessor::AudioProcessor(
    int feature_size,
    int sampling_rate,
    int frame_length,
    int hop_length,
    int fft_length,
    float max_frequency,
    float mel_floor
)
    : m_featureSize(feature_size)
    , m_samplingRate(sampling_rate)
    , m_frameLength(frame_length)
    , m_hopLength(hop_length)
    , m_fftLength(fft_length)
    , m_maxFrequency(max_frequency)
    , m_melFloor(mel_floor)
{
    if (m_fftLength < 4 || (m_fftLength & (m_fftLength - 1)) != 0) {
        throw std::invalid_argument("AudioProcessor: fft_length must be a power of two, got " + std::to_string(m_fftLength));
    }
    if (m_frameLength > m_fftLength) {
        throw std::invalid_argument("AudioProcessor: frame_length must not exceed fft_length");
    }

    // as OmniDebertaFeatureExtractor: periodic Hann window, HTK mel filters from 0 Hz without normalization
    m_window = AudioUtils::hannWindow(m_frameLength, true);
    m_melFilters = AudioUtils::melFilterBankHtk(m_fftLength / 2 + 1, m_featureSize, 0.0, m_maxFrequency, m_samplingRate);
    m_twiddles = AudioUtils::fftTwiddles(m_fftLength);
    m_halfTwiddles = AudioUtils::fftTwiddles(m_fftLength / 2);

    const int num_frequency_bins = m_fftLength / 2 + 1;
    m_melBins.assign(m_featureSize, {0, 0});
    for (int m = 0; m < m_featureSize; m++) {
        int first = 0, last = 0;
        for (int k = 0; k < num_frequency_bins; k++) {
            if (m_melFilters[(size_t)k * m_featureSize + m] == 0.0) continue;
            if (last == 0) first = k;
            last = k + 1;
        }
        m_melBins[m] = {first, last};
    }
}

std::vector<float> AudioProcessor::run(const Audio& audio)
{
    if (audio.sampling_rate != m_samplingRate) {
        throw std::invalid_argument("AudioProcessor::run: the waveform must be sampled at " + std::to_string(m_samplingRate)
            + " Hz, got " + std::to_string(audio.sampling_rate) + ". Resample it first");
    }

    // frames start every hop_length samples, the first one centered on the first sample (frame_length / 2 zeros on the left)
    const long pad = m_frameLength / 2;
    const int num_frames = numFrames(audio.waveform.size());

    // everything in double, only the features are float: near log(mel_floor) the features take the absolute error
    // of the mel energies / mel_floor, so the float32 rounding of the window, the frames or the FFT (as in torch)
    // turns into errors up to ~1e-3
    const int num_frequency_bins = m_fftLength / 2 + 1;
    std::vector<float> features((size_t)num_frames * m_featureSize);
    std::vector<std::complex<double>> packed(m_fftLength / 2);
    std::vector<std::complex<double>> spectrum(num_frequency_bins);
    std::vector<double> magnitude(num_frequency_bins);

    for (int i = 0; i < num_frames; i++) {
        const long start = (long)i * m_hopLength - pad;
        // the windowed frame, zero-padded to fft_length: written in order over the (re, im) pairs of packed, it is
        // the packing of rfftRadix2, packed[m] = x[2m] + i x[2m + 1]
        double* frame = reinterpret_cast<double*>(packed.data());
        for (int n = 0; n < m_fftLength; n++) {
            double sample = 0.0;
            if (n < m_frameLength && start + n >= 0) sample = (double)audio.waveform[start + n] * m_window[n];
            frame[n] = sample;
        }
        AudioUtils::rfftRadix2(packed, m_halfTwiddles, m_twiddles, spectrum);
        for (int k = 0; k < num_frequency_bins; k++)
            magnitude[k] = std::sqrt(spectrum[k].real() * spectrum[k].real() + spectrum[k].imag() * spectrum[k].imag());

        // log(magnitude @ mel_filters + mel_floor)
        for (int m = 0; m < m_featureSize; m++) {
            double energy = 0.0;
            for (int k = m_melBins[m].first; k < m_melBins[m].second; k++)
                energy += magnitude[k] * m_melFilters[(size_t)k * m_featureSize + m];
            features[(size_t)i * m_featureSize + m] = (float)std::log(energy + (double)m_melFloor);
        }
    }
    return features;
}

int AudioProcessor::numFrames(size_t num_samples) const
{
    // a frame is real when the last sample of its window is real audio: i * hop_length + frame_length < num_samples + pad
    const long last_end = (long)num_samples + m_frameLength / 2 - m_frameLength;
    return last_end > 0 ? (int)((last_end - 1) / m_hopLength + 1) : 0;
}

size_t AudioProcessor::samplesForFrames(int num_frames) const
{
    if (num_frames <= 0) return 0;
    return (size_t)(num_frames - 1) * m_hopLength + m_frameLength + 1 - m_frameLength / 2;
}

Preprocessor::Preprocessor(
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
    int max_length
)
    : m_tokenizer(std::move(tokenizer))
    , m_max_length(max_length)
    , m_imageSize(image_size)
    , m_patchSize(patch_size)
    , m_numChannels(num_channels)
    , m_numMelBins(num_mel_bins)
    , m_audioPaddingValue(audio_padding_value)
    , m_imageProcessor(std::move(image_processor))
    , m_audioProcessor(std::move(audio_processor))
    , m_generationConfig(std::move(generation_config))
    , m_maxPositionEmbeddings(max_position_embeddings)
{
    // as OmniDebertaProcessor: special tokens are looked up in the tokenizer by name
    m_padTokenId = tokenToId("[PAD]");
    m_bosTokenId = tokenToId("[CLS]");
    m_eosTokenId = tokenToId("[SEP]");
    m_embedTokenId = tokenToId("[EMBED]");
    m_boiTokenId = tokenToId("[IMG]");
    m_eoiTokenId = tokenToId("[/IMG]");
    m_boaTokenId = tokenToId("[AUD]");
    m_eoaTokenId = tokenToId("[/AUD]");
    m_imageTokenId = tokenToId("[IMG_PATCH]");
    m_audioTokenId = tokenToId("[AUD_FRAME]");
    m_describeTokenId = tokenToId("[DESCRIBE]");
    m_transcribeTokenId = tokenToId("[TRANSCRIBE]");
    m_segmentTokenId = tokenToId("[SEGMENT]");
    m_maskTokenId = tokenToId("[MASK]");
}

int Preprocessor::tokenToId(const std::string& token) const
{
    int32_t id = m_tokenizer->TokenToId(token);
    if (id < 0) {
        throw std::runtime_error("Preprocessor::tokenToId: token " + token + " is not in the tokenizer");
    }
    return id;
}

int Preprocessor::taskTokenId(Task task_type) const
{
    switch (task_type) {
        case Task::EMBED: return m_embedTokenId;
        case Task::DESCRIBE: return m_describeTokenId;
        case Task::TRANSCRIBE: return m_transcribeTokenId;
        case Task::SEGMENT: return m_segmentTokenId;
        default: throw std::invalid_argument("Preprocessor::taskTokenId: unknown task");
    }
}

InferInput Preprocessor::run(const Input& input)
{
    if (input.samples.empty()) {
        throw std::invalid_argument("Preprocessor::run: input samples cannot be empty");
    }

    const int task_token_id = taskTokenId(input.task);

    InferInput tokenized_input;
    tokenized_input.task = input.task;
    std::vector<std::vector<int>> batch_ids;
    std::vector<std::vector<float>> clips;
    batch_ids.reserve(input.samples.size());

    const bool generate = input.task == Task::DESCRIBE || input.task == Task::TRANSCRIBE;
    for (const auto& sample : input.samples) {
        const size_t first_clip = clips.size();
        std::vector<int> ids = prepareSample(sample.parts, task_token_id, tokenized_input, clips);
        if (generate) {
            const int last_clip_frames = clips.size() > first_clip ? (int)(clips.back().size() / m_numMelBins) : -1;
            tokenized_input.generation_start.push_back(appendSlots(ids, last_clip_frames));
        }
        batch_ids.push_back(std::move(ids));
    }

    padInputIds(batch_ids, tokenized_input);
    padInputFeatures(clips, tokenized_input);
    return tokenized_input;
}

std::vector<int> Preprocessor::prepareSample(
    const std::vector<Part>& parts,
    int task_token_id,
    InferInput& output,
    std::vector<std::vector<float>>& clips
)
{
    /*
    Same layout as OmniDebertaProcessor:
    [CLS] <task marker> <parts in order> [SEP]
        task  -> [EMBED] (no task), [DESCRIBE], [TRANSCRIBE] or [SEGMENT]
        text  -> tokens
        image -> [IMG] [IMG_PATCH] x (image_size / patch_size)^2 [/IMG]
        audio -> [AUD] [AUD_FRAME] x num_audio_tokens [/AUD]
    */
    if (parts.empty()) {
        throw std::invalid_argument("Preprocessor::prepareSample: each sample must have at least one part");
    }

    // as OmniDebertaProcessor, only audio is fitted into max_length; text is never truncated
    std::vector<size_t> clip_samples = fitAudio(parts);
    size_t clip_index = 0;

    std::vector<int> ids = {m_bosTokenId, task_token_id};
    for (const auto& part : parts) {
        switch (part.type) {
            case Modality::TEXT:
                appendText(part.text, ids);
                break;
            case Modality::IMAGE:
                appendImage(part.image, ids, output);
                break;
            case Modality::AUDIO:
                appendAudio(part.audio, clip_samples[clip_index++], ids, clips);
                break;
            default:
                throw std::invalid_argument("Preprocessor::prepareSample: unknown modality");
        }
    }
    ids.push_back(m_eosTokenId);
    return ids;
}

std::vector<size_t> Preprocessor::fitAudio(const std::vector<Part>& parts)
{
    /*
    OmniDebertaProcessor._fit_audio: the clips of a sample (in reading order) take the room its other tokens
    leave in max_length; a clip that does not fit loses its end, but keeps at least one audio token.
    Returns the number of samples to keep for every audio part.
    */
    std::vector<size_t> clip_samples;
    std::string words; // the text with every image / clip replaced by a space
    int num_images = 0;
    for (const auto& part : parts) {
        switch (part.type) {
            case Modality::TEXT:
                words += part.text;
                break;
            case Modality::IMAGE:
                words += " ";
                num_images++;
                break;
            case Modality::AUDIO:
                words += " ";
                clip_samples.push_back(part.audio.waveform.size());
                break;
            default:
                break;
        }
    }
    if (clip_samples.empty() || !m_audioProcessor) return clip_samples;

    const int grid = m_imageSize / m_patchSize;
    const int image_positions = grid * grid + 2;                          // [IMG] patches [/IMG]
    const int used = 3 + (int)m_tokenizer->Encode(words, false).size();   // [CLS] <task marker> words [SEP]
    int room = m_max_length - used - num_images * image_positions - 2 * (int)clip_samples.size();

    for (auto& samples : clip_samples) {
        const int limit = std::max(room, 1);
        if (numAudioTokens(m_audioProcessor->numFrames(samples)) > limit) {
            // fewest samples that make `limit` audio tokens
            samples = std::min(samples, m_audioProcessor->samplesForFrames(4 * (limit - 1) + 1));
        }
        room -= numAudioTokens(m_audioProcessor->numFrames(samples));
    }
    return clip_samples;
}

int Preprocessor::numAudioTokens(int num_frames)
{
    // two stride-2 convolutions of the audio stem: four mel frames make one audio token
    return num_frames > 0 ? ((num_frames - 1) / 2) / 2 + 1 : 0;
}

void Preprocessor::appendText(const std::string& text, std::vector<int>& ids)
{
    // special tokens are inserted by prepareSample; text pieces are encoded on their own,
    // as the tokenizer does between added tokens
    auto text_ids = m_tokenizer->Encode(text, false);
    ids.insert(ids.end(), text_ids.begin(), text_ids.end());
}

void Preprocessor::appendImage(const Image& image, std::vector<int>& ids, InferInput& output)
{
    if (!m_imageProcessor) {
        throw std::runtime_error("Preprocessor::appendImage: this model is built without the image modality");
    }

    std::vector<float> pixel_values = m_imageProcessor->run(image);
    const size_t expected = (size_t)m_numChannels * m_imageSize * m_imageSize;
    if (pixel_values.size() != expected) {
        throw std::runtime_error("Preprocessor::appendImage: image processor returned " + std::to_string(pixel_values.size())
            + " values, expected " + std::to_string(expected));
    }
    output.pixel_values.insert(output.pixel_values.end(), pixel_values.begin(), pixel_values.end());

    const int grid = m_imageSize / m_patchSize;
    ids.push_back(m_boiTokenId);
    ids.insert(ids.end(), grid * grid, m_imageTokenId);
    ids.push_back(m_eoiTokenId);
}

void Preprocessor::appendAudio(const Audio& audio, size_t max_samples, std::vector<int>& ids, std::vector<std::vector<float>>& clips)
{
    if (!m_audioProcessor) {
        throw std::runtime_error("Preprocessor::appendAudio: this model is built without the audio modality");
    }

    std::vector<float> features;
    if (max_samples < audio.waveform.size()) {
        Audio fitted;
        fitted.sampling_rate = audio.sampling_rate;
        fitted.waveform.assign(audio.waveform.begin(), audio.waveform.begin() + max_samples);
        features = m_audioProcessor->run(fitted);
    } else {
        features = m_audioProcessor->run(audio);
    }
    if (features.size() % m_numMelBins != 0) {
        throw std::runtime_error("Preprocessor::appendAudio: audio processor returned " + std::to_string(features.size())
            + " values, not a multiple of num_mel_bins " + std::to_string(m_numMelBins));
    }

    const int num_tokens = numAudioTokens((int)(features.size() / m_numMelBins));

    ids.push_back(m_boaTokenId);
    ids.insert(ids.end(), num_tokens, m_audioTokenId);
    ids.push_back(m_eoaTokenId);

    clips.push_back(std::move(features));
}

int Preprocessor::appendSlots(std::vector<int>& ids, int last_clip_frames) const
{
    /*
    OmniDebertaGenerationMixin.generate: [MASK] slots before the final [SEP], as many as
        max_new_tokens, or from the length of the last clip (audio), or default_new_tokens;
        at least 4 unless max_new_tokens is set, and within max_position_embeddings.
    Returns the position of the first slot.
    */
    if (!m_generationConfig) {
        throw std::runtime_error("Preprocessor::appendSlots: this model has no generation_config.json");
    }

    const GenerationConfig& config = *m_generationConfig;
    long length = config.m_maxNewTokens;
    if (length < 0 && last_clip_frames >= 0) {
        const double seconds = last_clip_frames * config.m_secondsPerFrame;
        length = (long)std::ceil(config.m_tokensPerSecond * seconds) + config.m_extraTokens;
    } else if (length < 0) {
        length = config.m_defaultNewTokens;
    }
    if (config.m_maxNewTokens < 0) length = std::max(4L, length);
    length = std::max(0L, std::min(length, (long)m_maxPositionEmbeddings - (long)ids.size()));

    const int start = (int)ids.size() - 1;
    ids.insert(ids.end() - 1, length, m_maskTokenId);
    return start;
}

void Preprocessor::padInputIds(std::vector<std::vector<int>>& batch_ids, InferInput& output)
{
    size_t longest = std::max_element(batch_ids.begin(), batch_ids.end(),
        [](const auto& a, const auto& b) { return a.size() < b.size(); })->size();

    output.input_ids.reserve(batch_ids.size());
    output.attention_mask.reserve(batch_ids.size());

    for (auto& ids : batch_ids) {
        size_t original_len = ids.size();
        size_t pad_len = longest - original_len;

        std::vector<int> mask(original_len, 1);
        mask.insert(mask.end(), pad_len, 0);
        ids.insert(ids.end(), pad_len, m_padTokenId);

        output.input_ids.push_back(std::move(ids));
        output.attention_mask.push_back(std::move(mask));
    }
}

void Preprocessor::padInputFeatures(const std::vector<std::vector<float>>& clips, InferInput& output)
{
    if (clips.empty()) return;

    const int num_mel_bins = m_numMelBins;
    int max_frames = 1; // the feature extractor always gives at least one frame
    for (const auto& clip : clips) {
        max_frames = std::max(max_frames, (int)(clip.size() / num_mel_bins));
    }

    // padded frames take the feature extractor's padding_value
    output.input_features.assign(clips.size() * max_frames * num_mel_bins, m_audioPaddingValue);
    output.num_frames.reserve(clips.size());
    for (size_t c = 0; c < clips.size(); c++) {
        std::copy(clips[c].begin(), clips[c].end(), output.input_features.begin() + c * max_frames * num_mel_bins);
        output.num_frames.push_back((int)(clips[c].size() / num_mel_bins));
    }
}

} // namespace omni
