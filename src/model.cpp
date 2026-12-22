#include "omnideberta.h"
#include "config.h"
#include "tokenizer.h"
#include "preprocessor.h"
#include "postprocessor.h"
#include "generator.h"
#include "runtime.h"
#include "image_utils.h"
#include "audio_utils.h"
#include "log.h"
#include <algorithm>
#ifdef OMNI_TIMINGS
#include <chrono>
#endif
#include <cmath>
#include <filesystem>
#include <numeric>
#include <stdexcept>

namespace omni {

namespace {

// general.file_type (as llama.cpp) -> the type of the converted weights
FType ftypeFromFileType(uint32_t file_type) {
    switch (file_type) {
        case 0: return FType::FP32;
        case 1: return FType::FP16;
        case 7: return FType::Q8_0;
        default: throw std::runtime_error("Model: unknown general.file_type " + std::to_string(file_type));
    }
}

bool hasPrefix(const std::map<std::string, ggml_tensor*>& tensors, const std::string& prefix) {
    auto it = tensors.lower_bound(prefix);
    return it != tensors.end() && it->first.compare(0, prefix.size(), prefix) == 0;
}

template <typename T, typename V>
bool contains(const std::vector<T>& values, const V& value) {
    return std::find(values.begin(), values.end(), value) != values.end();
}

float iou(const Box& a, const Box& b) {
    const float w = std::max(0.0f, std::min(a.x1, b.x1) - std::max(a.x0, b.x0));
    const float h = std::max(0.0f, std::min(a.y1, b.y1) - std::max(a.y0, b.y0));
    return w * h / ((a.x1 - a.x0) * (a.y1 - a.y0) + (b.x1 - b.x0) * (b.y1 - b.y0) - w * h);
}

} // namespace

struct Model::Impl {
    Config config;
    FType ftype = FType::FP32;
    std::shared_ptr<Tokenizer> tokenizer;
    std::unique_ptr<Preprocessor> pre;
    std::unique_ptr<Runtime> runtime;
    std::unique_ptr<Postprocessor> post;
    std::unique_ptr<Generator> generator; // nullptr: no describe / transcribe
#ifdef OMNI_TIMINGS
    Timings timings; // of the last forward: the preprocessing and forward times (Model::run adds the postprocessing)
#endif

    // describe / transcribe: the generation loop; tokenized: the preprocessed batch
    Outputs forward(const Input& input, InferInput& tokenized);
    std::vector<std::string> generate(const std::vector<Sample>& samples, Task task);
    std::vector<Prediction> topK(const float* logits, size_t vocab, int top_k);
};

Model::Model(std::unique_ptr<Impl> impl) : m_impl(std::move(impl)) {}
Model::Model(Model&&) noexcept = default;
Model& Model::operator=(Model&&) noexcept = default;
Model::~Model() = default;

Model Model::load(const std::string& path, const Options& options) {
    initLog();
    if (!std::filesystem::is_regular_file(path))
        throw std::runtime_error("Model: " + path + " not found: give the .gguf file of scripts/convert.py");
    auto weights = std::make_unique<Weights>(path);
    const std::string architecture = weights->getString("general.architecture");
    if (architecture != "omnideberta")
        throw std::runtime_error("Model: " + path + " is a " + architecture + " model, not an OmniDeBERTa one");
    const uint32_t version = weights->getUint32("omnideberta.format_version");
    if (version < FORMAT_VERSION)
        throw std::runtime_error("Model: " + path + " has the old format version " + std::to_string(version) + ", this "
            "library reads " + std::to_string(FORMAT_VERSION) + ": convert the model again with scripts/convert.py");
    if (version > FORMAT_VERSION)
        throw std::runtime_error("Model: " + path + " has format version " + std::to_string(version)
            + ", newer than this library reads (" + std::to_string(FORMAT_VERSION) + "): update the library");

    auto impl = std::make_unique<Impl>();
    impl->config = Config::fromJson(
        weights->getString("omnideberta.config"),
        weights->getString("omnideberta.processor_config"),
        weights->has("omnideberta.generation_config") ? weights->getString("omnideberta.generation_config") : ""
    );
    impl->ftype = ftypeFromFileType(weights->getUint32("general.file_type"));
    const Config& cfg = impl->config;
    const std::vector<Modality> modalities = cfg.resolveModalities(options.modalities);
    const bool has_images = contains(modalities, Modality::IMAGE);
    const bool has_audio = contains(modalities, Modality::AUDIO);

    auto tokenizer = std::make_shared<Tokenizer>(weights->getString("omnideberta.tokenizer"));
    impl->tokenizer = tokenizer;

    std::unique_ptr<ImageProcessor> image_processor;
    if (has_images && cfg.m_imageProcessorConfig) {
        const ImageProcessorConfig& img = *cfg.m_imageProcessorConfig;
        image_processor = std::make_unique<ImageProcessor>(
            img.m_doConvertRgb,
            img.m_doResize,
            img.m_doRescale,
            img.m_doNormalize,
            img.m_height,
            img.m_width,
            img.m_resample,
            img.m_rescaleFactor,
            img.m_imageMean,
            img.m_imageStd
        );
    }
    std::unique_ptr<AudioProcessor> audio_processor;
    if (has_audio && cfg.m_audioProcessorConfig) {
        const AudioProcessorConfig& aud = *cfg.m_audioProcessorConfig;
        audio_processor = std::make_unique<AudioProcessor>(
            aud.m_featureSize,
            aud.m_samplingRate,
            aud.m_frameLength,
            aud.m_hopLength,
            aud.m_fftLength,
            aud.m_maxFrequency,
            aud.m_melFloor
        );
    }

    impl->pre = std::make_unique<Preprocessor>(
        tokenizer,
        cfg.m_imageSize,
        cfg.m_patchSize,
        cfg.m_numChannels,
        cfg.m_numMelBins,
        cfg.m_audioProcessorConfig ? cfg.m_audioProcessorConfig->m_paddingValue : 0.0f,
        std::move(image_processor),
        std::move(audio_processor),
        cfg.m_generationConfig,
        cfg.m_maxPositionEmbeddings,
        cfg.m_maxLength
    );
    impl->post = std::make_unique<Postprocessor>(tokenizer);

    // the tensors of the modalities to load; the segmentation head works on images
    std::vector<std::string> skip = Encoder::skippedTensors(modalities);
    if (!has_images) skip.push_back("segment_");
    weights->createTensors(skip, Encoder::gatheredTensors());
    const std::map<std::string, ggml_tensor*>& tensors = weights->tensors();

    deberta_hparams hparams = {};
    hparams.max_position_embeddings = cfg.m_maxPositionEmbeddings;
    hparams.hidden_size = cfg.m_hiddenSize;
    hparams.num_attention_heads = cfg.m_numAttentionHeads;
    hparams.num_hidden_layers = cfg.m_numHiddenLayers;
    hparams.position_buckets = cfg.m_positionBuckets;
    hparams.max_relative_positions = cfg.m_maxRelativePositions;
    hparams.layer_norm_eps = cfg.m_layerNormEps;
    hparams.pos_att_flags = (contains(cfg.m_posAttType, "c2p") ? 1 : 0) | (contains(cfg.m_posAttType, "p2c") ? 2 : 0);

    auto encoder = std::make_unique<Encoder>(
        tensors,
        hparams,
        cfg.m_imageTokenId,
        cfg.m_audioTokenId,
        cfg.m_modalExperts,
        cfg.m_expertRoutedTokenIds,
        cfg.m_imageSize,
        cfg.m_patchSize,
        cfg.m_numChannels,
        cfg.m_relative2dLayers,
        cfg.m_relative2dStride,
        cfg.m_numMelBins,
        modalities
    );

    // embed: the state of the first [EMBED] (embed_token_pooling) or of [CLS] -> pooler -> L2 normalize
    auto embed_head = std::make_unique<EmbedHead>(tensors, cfg.m_embedTokenPooling, cfg.m_embedTokenId);

    // the heads the checkpoint has (the embedders have none)
    std::unique_ptr<SegmentHead> segment_head;
    if (hasPrefix(tensors, "segment_")) {
        segment_head = std::make_unique<SegmentHead>(
            tensors,
            cfg.m_segmentTokenId,
            cfg.m_imageTokenId,
            cfg.m_imageSize,
            cfg.m_patchSize,
            cfg.m_segmentHeadDim,
            cfg.m_segmentBoxHead,
            cfg.m_layerNormEps
        );
    }

    // the logits at the [MASK] tokens: masked word prediction and generation
    std::unique_ptr<LMHead> lm_head;
    if (hasPrefix(tensors, "lm_head.")) {
        lm_head = std::make_unique<LMHead>(tensors, encoder->wordEmbeddings(), cfg.m_maskTokenId, cfg.m_layerNormEps);

        if (cfg.m_generationConfig) {
            // the word of every token for the repetition penalty (HF compares token ids only without the penalty)
            std::vector<int32_t> word_keys;
            if (cfg.m_generationConfig->m_repetitionPenalty > 1.0) {
                word_keys = weights->getInt32Array("omnideberta.word_keys");
                if ((int64_t)word_keys.size() != encoder->wordEmbeddings()->ne[1])
                    throw std::runtime_error("Model: " + path + " has " + std::to_string(word_keys.size())
                        + " word keys for a vocabulary of " + std::to_string(encoder->wordEmbeddings()->ne[1]));
            }

            const int patches_per_image = (cfg.m_imageSize / cfg.m_patchSize) * (cfg.m_imageSize / cfg.m_patchSize);
            impl->generator = std::make_unique<Generator>(
                *cfg.m_generationConfig,
                std::move(word_keys),
                cfg.m_maskTokenId,
                cfg.m_blankTokenId,
                cfg.m_eosTokenId,
                cfg.m_padTokenId,
                cfg.m_bosTokenId,
                cfg.m_imageTokenId,
                cfg.m_boaTokenId,
                patches_per_image
            );
        }
    }

    impl->runtime = std::make_unique<Runtime>(
        options.device,
        options.n_threads,
        std::move(weights),
        std::move(encoder),
        std::move(embed_head),
        std::move(segment_head),
        std::move(lm_head)
    );
    return Model(std::move(impl));
}

Outputs Model::Impl::forward(const Input& input, InferInput& tokenized) {
    if (input.task == Task::DESCRIBE || input.task == Task::TRANSCRIBE) {
        if (!generator)
            throw std::runtime_error("Model: " + to_string(input.task) + " needs the checkpoint with the LM head and generation_config.json");
    }
    if (input.task == Task::SEGMENT && !runtime->hasSegmentHead())
        throw std::runtime_error("Model: segment needs the checkpoint with the segmentation head, loaded with the image modality");

#ifdef OMNI_TIMINGS
    const auto start = std::chrono::steady_clock::now();
#endif
    tokenized = pre->run(input);
#ifdef OMNI_TIMINGS
    const auto preprocessed = std::chrono::steady_clock::now();
#endif

    // describe / transcribe: the generator loop of forward passes ("sequences", "scores")
    Outputs outputs = input.task == Task::DESCRIBE || input.task == Task::TRANSCRIBE
        ? generator->generate(*runtime, tokenized) : runtime->infer(tokenized);

#ifdef OMNI_TIMINGS
    using ms = std::chrono::duration<double, std::milli>;
    timings.preprocess_ms = ms(preprocessed - start).count();
    timings.forward_ms = ms(std::chrono::steady_clock::now() - preprocessed).count();
#endif
    return outputs;
}

std::vector<std::string> Model::Impl::generate(const std::vector<Sample>& samples, Task task) {
    std::vector<std::string> texts;
    if (samples.empty()) return texts;

    const Input input{samples, task};
    InferInput tokenized;
    Outputs outputs = forward(input, tokenized);
    for (auto& result : post->run(outputs, input, 0.0f).samples)
        texts.push_back(std::move(result.text));
    return texts;
}

std::vector<Prediction> Model::Impl::topK(const float* logits, size_t vocab, int top_k) {
    const float max = *std::max_element(logits, logits + vocab);
    double sum = 0.0;
    for (size_t v = 0; v < vocab; v++) sum += std::exp((double)logits[v] - max);

    const size_t k = std::min((size_t)top_k, vocab);
    std::vector<int32_t> ids(vocab);
    std::iota(ids.begin(), ids.end(), 0);
    std::partial_sort(ids.begin(), ids.begin() + k, ids.end(), [&](int32_t a, int32_t b) { return logits[a] > logits[b]; });

    std::vector<Prediction> predictions(k);
    for (size_t i = 0; i < k; i++) {
        predictions[i].id = ids[i];
        predictions[i].token = tokenizer->Decode({ids[i]}, false);
        predictions[i].score = (float)(std::exp((double)logits[ids[i]] - max) / sum);
    }
    return predictions;
}

std::vector<float> Model::embed(const Sample& sample) {
    return embedBatch({sample})[0];
}

std::vector<std::vector<float>> Model::embedBatch(const std::vector<Sample>& samples) {
    std::vector<std::vector<float>> embeddings;
    if (samples.empty()) return embeddings;

    for (auto& result : run(Input{samples, Task::EMBED}).samples)
        embeddings.push_back(std::move(result.embedding));
    return embeddings;
}

std::string Model::describe(const Sample& sample) {
    return m_impl->generate({sample}, Task::DESCRIBE)[0];
}

std::vector<std::string> Model::describeBatch(const std::vector<Sample>& samples) {
    return m_impl->generate(samples, Task::DESCRIBE);
}

std::string Model::transcribe(const Sample& sample) {
    return m_impl->generate({sample}, Task::TRANSCRIBE)[0];
}

std::vector<std::string> Model::transcribeBatch(const std::vector<Sample>& samples) {
    return m_impl->generate(samples, Task::TRANSCRIBE);
}

Segmentation Model::segment(const Image& image, const std::string& query, float threshold) {
    return segmentBatch({Sample{image, query}}, threshold)[0];
}

std::vector<Segmentation> Model::segmentBatch(const std::vector<Sample>& samples, float threshold) {
    std::vector<Segmentation> segmentations;
    if (samples.empty()) return segmentations;

    Results results = run(Input{samples, Task::SEGMENT}, threshold);
    const Config& cfg = m_impl->config;
    for (size_t b = 0; b < samples.size(); b++) {
        const auto& parts = samples[b].parts;
        auto image = std::find_if(parts.begin(), parts.end(), [](const Part& part) { return part.type == Modality::IMAGE; });
        if (image == parts.end())
            throw std::invalid_argument("Model::segmentBatch: sample " + std::to_string(b) + " has no image");

        Result& result = results.samples[b];
        Segmentation segmentation;
        segmentation.width = image->image.width;
        segmentation.height = image->image.height;
        segmentation.grid = cfg.m_imageSize / cfg.m_patchSize;
        segmentation.logits = std::move(result.segment_logits);
        segmentation.mask = std::move(result.segment_mask);

        // every patch of the mask predicts the box of its instance (in pixels of the model input):
        // one box per instance, from its most confident patch
        if (!result.segment_boxes.empty()) {
            const float sx = (float)segmentation.width / cfg.m_imageSize;
            const float sy = (float)segmentation.height / cfg.m_imageSize;
            std::vector<size_t> patches;
            for (size_t p = 0; p < segmentation.mask.size(); p++)
                if (segmentation.mask[p]) patches.push_back(p);
            std::sort(patches.begin(), patches.end(),
                [&](size_t a, size_t c) { return segmentation.logits[a] > segmentation.logits[c]; });

            for (size_t p : patches) {
                const float* raw = &result.segment_boxes[p * 4];
                Box box;
                box.x0 = raw[0] * sx;
                box.y0 = raw[1] * sy;
                box.x1 = raw[2] * sx;
                box.y1 = raw[3] * sy;
                box.score = 1.0f / (1.0f + std::exp(-segmentation.logits[p]));
                const bool known = std::any_of(segmentation.boxes.begin(), segmentation.boxes.end(),
                    [&](const Box& kept) { return iou(box, kept) >= 0.5f; });
                if (!known) segmentation.boxes.push_back(box);
            }
        }
        segmentations.push_back(std::move(segmentation));
    }
    return segmentations;
}

std::vector<std::vector<Prediction>> Model::fillMask(const Sample& sample, int top_k) {
    return fillMaskBatch({sample}, top_k)[0];
}

std::vector<std::vector<std::vector<Prediction>>> Model::fillMaskBatch(const std::vector<Sample>& samples, int top_k) {
    if (!supportsFillMask())
        throw std::runtime_error("Model: fillMask needs the checkpoint with the LM head");
    if (top_k < 1)
        throw std::invalid_argument("Model::fillMaskBatch: top_k must be positive");

    std::vector<std::vector<std::vector<Prediction>>> predictions(samples.size());
    if (samples.empty()) return predictions;

    // the embed task (no marker): the LM head runs whenever the batch has [MASK] tokens
    InferInput tokenized;
    Outputs outputs = m_impl->forward(Input{samples, Task::EMBED}, tokenized);
    auto logits = outputs.tensors.find("mask_logits"); // [1, 1, masks, vocab], the masks in reading order
    if (logits == outputs.tensors.end()) return predictions; // no [MASK] in the batch

    const size_t vocab = logits->second.shape.back();
    const int mask_token_id = m_impl->config.m_maskTokenId;
    size_t row = 0;
    for (size_t b = 0; b < samples.size(); b++) {
        for (int id : tokenized.input_ids[b]) {
            if (id != mask_token_id) continue;
            predictions[b].push_back(m_impl->topK(logits->second.data.data() + row * vocab, vocab, top_k));
            row++;
        }
    }
    return predictions;
}

bool Model::supports(Task task) const {
    switch (task) {
        case Task::EMBED: return true;
        case Task::DESCRIBE:
        case Task::TRANSCRIBE: return m_impl->generator != nullptr;
        case Task::SEGMENT: return m_impl->runtime->hasSegmentHead();
        default: return false;
    }
}

FType Model::ftype() const {
    return m_impl->ftype;
}

bool Model::supportsFillMask() const {
    return m_impl->runtime->hasLMHead();
}

Results Model::run(const Input& input, float threshold) {
    InferInput tokenized;
    Outputs outputs = m_impl->forward(input, tokenized);

#ifdef OMNI_TIMINGS
    const auto start = std::chrono::steady_clock::now();
#endif
    Results results = m_impl->post->run(outputs, input, threshold);
#ifdef OMNI_TIMINGS
    m_impl->timings.postprocess_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    results.timings = m_impl->timings;
#endif
    results.outputs = std::move(outputs);
    return results;
}

std::string Model::decode(const std::vector<int32_t>& ids, bool skip_special_tokens) {
    return m_impl->tokenizer->Decode(ids, skip_special_tokens);
}

Image loadImage(const std::string& path) {
    return ImageUtils::loadImage(path);
}

Audio loadWav(const std::string& path) {
    return AudioUtils::loadWav(path);
}

} // namespace omni
