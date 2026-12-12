#include "config.h"
#include "json_parser.h"
#include "cJSON.h"
#include <algorithm>
#include <fstream>
#include <memory>
#include <stdexcept>

namespace omni {

namespace {

using JsonPtr = std::unique_ptr<cJSON, decltype(&cJSON_Delete)>;

JsonPtr parseJsonFile(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("Config: failed to open " + path);
    std::string blob((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());

    cJSON* root = cJSON_Parse(blob.c_str());
    if (!root) throw std::runtime_error("Config: failed to parse JSON " + path);
    return JsonPtr(root, cJSON_Delete);
}

std::shared_ptr<const ImageProcessorConfig> parseImageProcessorConfig(cJSON* root) {
    cJSON* size = JsonParser::getObject(root, "size");
    auto cfg = std::make_shared<ImageProcessorConfig>();
    cfg->m_doConvertRgb = JsonParser::getBool(root, "do_convert_rgb");
    cfg->m_doResize = JsonParser::getBool(root, "do_resize");
    cfg->m_doRescale = JsonParser::getBool(root, "do_rescale");
    cfg->m_doNormalize = JsonParser::getBool(root, "do_normalize");
    cfg->m_height = JsonParser::getInt(size, "height");
    cfg->m_width = JsonParser::getInt(size, "width");
    cfg->m_resample = imageResampleFromInt(JsonParser::getInt(root, "resample"));
    cfg->m_rescaleFactor = JsonParser::getFloat(root, "rescale_factor");
    cfg->m_imageMean = JsonParser::getFloatArray(root, "image_mean");
    cfg->m_imageStd = JsonParser::getFloatArray(root, "image_std");
    return cfg;
}

std::shared_ptr<const AudioProcessorConfig> parseAudioProcessorConfig(cJSON* root) {
    auto cfg = std::make_shared<AudioProcessorConfig>();
    cfg->m_featureSize = JsonParser::getInt(root, "feature_size");
    cfg->m_samplingRate = JsonParser::getInt(root, "sampling_rate");
    cfg->m_frameLength = JsonParser::getInt(root, "frame_length");
    cfg->m_hopLength = JsonParser::getInt(root, "hop_length");
    cfg->m_fftLength = JsonParser::getInt(root, "fft_length");
    cfg->m_maxFrequency = JsonParser::getFloat(root, "max_frequency");
    cfg->m_melFloor = JsonParser::getFloat(root, "mel_floor");
    cfg->m_paddingValue = JsonParser::getFloat(root, "padding_value");
    return cfg;
}

// a probability in (0, 1], or -1 when the key is absent or null (HF None)
double parseOptionalThreshold(cJSON* root, const char* key) {
    cJSON* item = cJSON_GetObjectItem(root, key);
    if (!item || cJSON_IsNull(item)) return -1.0;
    if (!cJSON_IsNumber(item) || !(item->valuedouble > 0.0 && item->valuedouble <= 1.0))
        throw std::invalid_argument(std::string("Config: generation_config.json ") + key + " must be in (0, 1] or null");
    return item->valuedouble;
}

std::shared_ptr<const GenerationConfig> parseGenerationConfig(cJSON* root) {
    auto cfg = std::make_shared<GenerationConfig>();
    cfg->m_maxNewTokens = JsonParser::getIntOptional(root, "max_new_tokens", -1, -1);
    cfg->m_tokensPerSecond = JsonParser::getDouble(root, "tokens_per_second");
    cfg->m_extraTokens = JsonParser::getInt(root, "extra_tokens");
    cfg->m_secondsPerFrame = JsonParser::getDouble(root, "seconds_per_frame");
    cfg->m_defaultNewTokens = JsonParser::getInt(root, "default_new_tokens");
    cfg->m_tokensPerStep = JsonParser::getInt(root, "tokens_per_step");
    cfg->m_blockSize = JsonParser::getInt(root, "block_size");
    cfg->m_descriptionBlockSize = JsonParser::getInt(root, "description_block_size");
    cfg->m_threshold = parseOptionalThreshold(root, "threshold");
    cfg->m_descriptionThreshold = parseOptionalThreshold(root, "description_threshold");
    cfg->m_repetitionPenalty = JsonParser::getDouble(root, "repetition_penalty");
    cfg->m_repetitionWindow = JsonParser::getInt(root, "repetition_window");
    cfg->m_numCandidates = JsonParser::getInt(root, "num_candidates");
    cfg->m_dropRepeatedSlots = JsonParser::getBool(root, "drop_repeated_slots");
    cfg->m_temperature = JsonParser::getDouble(root, "temperature");
    cfg->m_stopAtEos = JsonParser::getBool(root, "stop_at_eos");
    return cfg;
}

} // namespace

Config Config::fromDir(const std::string& model_dir) {
    JsonPtr root = parseJsonFile(model_dir + "/config.json");

    const std::string model_type = JsonParser::getStringOptional(root.get(), "model_type");
    if (model_type != "omni_deberta")
        throw std::invalid_argument("Config: " + model_dir + "/config.json has model_type \"" + model_type + "\", expected omni_deberta");

    Config cfg;
    for (const auto& modality : JsonParser::getStringArray(root.get(), "modalities")) {
        cfg.m_modalities.push_back(modalityFromString(modality));
    }

    // image / audio preprocessing parameters live in processor_config.json next to config.json
    JsonPtr processor_root = parseJsonFile(model_dir + "/processor_config.json");
    const auto has = [&](Modality modality) {
        return std::find(cfg.m_modalities.begin(), cfg.m_modalities.end(), modality) != cfg.m_modalities.end();
    };
    if (has(Modality::IMAGE)) {
        cfg.m_imageProcessorConfig = parseImageProcessorConfig(JsonParser::getObject(processor_root.get(), "image_processor"));
    }
    if (has(Modality::AUDIO)) {
        cfg.m_audioProcessorConfig = parseAudioProcessorConfig(JsonParser::getObject(processor_root.get(), "feature_extractor"));
    }

    // describe / transcribe parameters: generation_config.json next to config.json (the checkpoints with the LM head)
    const std::string generation_config_path = model_dir + "/generation_config.json";
    if (std::ifstream(generation_config_path)) {
        cfg.m_generationConfig = parseGenerationConfig(parseJsonFile(generation_config_path).get());
    }

    cJSON* r = root.get();
    cfg.m_padTokenId = JsonParser::getInt(r, "pad_token_id");
    cfg.m_bosTokenId = JsonParser::getInt(r, "bos_token_id");
    cfg.m_eosTokenId = JsonParser::getInt(r, "eos_token_id");
    cfg.m_embedTokenId = JsonParser::getInt(r, "embed_token_id");
    cfg.m_boiTokenId = JsonParser::getInt(r, "boi_token_id");
    cfg.m_eoiTokenId = JsonParser::getInt(r, "eoi_token_id");
    cfg.m_boaTokenId = JsonParser::getInt(r, "boa_token_id");
    cfg.m_eoaTokenId = JsonParser::getInt(r, "eoa_token_id");
    cfg.m_imageTokenId = JsonParser::getInt(r, "image_token_id");
    cfg.m_audioTokenId = JsonParser::getInt(r, "audio_token_id");
    cfg.m_imageSize = JsonParser::getInt(r, "image_size");
    cfg.m_patchSize = JsonParser::getInt(r, "patch_size");
    cfg.m_numChannels = JsonParser::getInt(r, "num_channels");
    cfg.m_numMelBins = JsonParser::getInt(r, "num_mel_bins");
    cfg.m_maxPositionEmbeddings = JsonParser::getInt(r, "max_position_embeddings");
    cfg.m_embedTokenPooling = JsonParser::getBool(r, "embed_token_pooling");
    cfg.m_modalExperts = JsonParser::getBool(r, "modal_experts");
    cfg.m_expertRoutedTokenIds = JsonParser::getIntArray(r, "expert_routed_token_ids");
    cfg.m_relative2dLayers = JsonParser::getIntArray(r, "relative_2d_layers");
    cfg.m_relative2dStride = JsonParser::getInt(r, "relative_2d_stride");
    cfg.m_maskTokenId = JsonParser::getInt(r, "mask_token_id");
    cfg.m_blankTokenId = JsonParser::getInt(r, "blank_token_id");
    cfg.m_layerNormEps = JsonParser::getFloat(r, "layer_norm_eps");
    cfg.m_segmentTokenId = JsonParser::getInt(r, "segment_token_id");
    cfg.m_segmentHeadDim = JsonParser::getInt(r, "segment_head_dim");
    cfg.m_segmentBoxHead = JsonParser::getBool(r, "segment_box_head");
    cfg.m_maxLength = JsonParser::getInt(processor_root.get(), "max_length");
    return cfg;
}

std::vector<Modality> Config::resolveModalities(const std::vector<Modality>& requested) const {
    if (requested.empty()) return m_modalities;
    for (Modality modality : requested) {
        if (std::find(m_modalities.begin(), m_modalities.end(), modality) == m_modalities.end())
            throw std::invalid_argument("Config: the model has no " + to_string(modality) + " modality");
    }
    if (std::find(requested.begin(), requested.end(), Modality::TEXT) == requested.end())
        throw std::invalid_argument("Config: the modalities must include text");
    return requested;
}

} // namespace omni
