#pragma once
#include "types.h"
#include <memory>
#include <string>
#include <vector>

namespace omni {

// processor_config.json["image_processor"]
class ImageProcessorConfig {
public:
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

// processor_config.json["feature_extractor"]
class AudioProcessorConfig {
public:
    int m_featureSize;
    int m_samplingRate;
    int m_frameLength;
    int m_hopLength;
    int m_fftLength;
    float m_maxFrequency;
    float m_melFloor;
    float m_paddingValue;
};

// generation_config.json (HF OmniDebertaGenerationConfig)
class GenerationConfig {
public:
    int m_maxNewTokens; // -1: the slots from the clip length, default_new_tokens without audio
    double m_tokensPerSecond;
    int m_extraTokens;
    double m_secondsPerFrame;
    int m_defaultNewTokens;
    int m_tokensPerStep;
    int m_blockSize;
    int m_descriptionBlockSize;
    double m_threshold;             // with audio: the other slots of the block at least this confident are fixed in the same pass; < 0: none
    double m_descriptionThreshold;  // the same without audio
    double m_repetitionPenalty;
    int m_repetitionWindow;
    int m_numCandidates;
    bool m_dropRepeatedSlots;
    double m_temperature;
    bool m_stopAtEos;
};

// config.json (HF OmniDebertaConfig) + processor_config.json + generation_config.json (optional);
// the encoder sizes come from the ggml file header
class Config {
public:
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
    int m_imageSize;
    int m_patchSize;
    int m_numChannels;
    int m_numMelBins;
    int m_maxPositionEmbeddings;
    int m_hiddenSize;
    int m_numAttentionHeads;
    int m_numHiddenLayers;
    int m_positionBuckets;       // HF default 512
    int m_maxRelativePositions;  // HF default -1: max_position_embeddings
    std::vector<std::string> m_posAttType; // c2p / p2c, HF default c2p
    bool m_embedTokenPooling;
    bool m_modalExperts; // one feed-forward expert per modality (false: one feed-forward block)
    std::vector<int> m_expertRoutedTokenIds; // special tokens routed to the expert of their sequence's medium
    std::vector<int> m_relative2dLayers; // 1-based layers in which image patches take 2-D relative positions
    int m_relative2dStride; // position step between two patch rows in those layers
    int m_maskTokenId;
    int m_blankTokenId;
    float m_layerNormEps;
    int m_segmentTokenId;
    int m_segmentHeadDim;   // width of the segmentation query / key MLPs; 0: no MLPs
    bool m_segmentBoxHead;  // the segmentation also predicts instance boxes
    std::vector<Modality> m_modalities;
    int m_maxLength;
    // nullptr when the modality is not in m_modalities
    std::shared_ptr<const ImageProcessorConfig> m_imageProcessorConfig;
    std::shared_ptr<const AudioProcessorConfig> m_audioProcessorConfig;
    std::shared_ptr<const GenerationConfig> m_generationConfig; // nullptr: no describe / transcribe

    // the JSON of config.json, processor_config.json and generation_config.json ("": the checkpoint has none), as the
    // GGUF file of scripts/convert.py holds them
    static Config fromJson(const std::string& config, const std::string& processor_config, const std::string& generation_config);

    // the modalities to build the model for: the requested ones, all of the config when none
    std::vector<Modality> resolveModalities(const std::vector<Modality>& requested) const;
};

} // namespace omni
