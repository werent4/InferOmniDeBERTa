#pragma once
// OmniDeBERTa inference (ggml): embeddings, descriptions, transcripts, referring segmentation and masked words
// for text, images and audio.
//
//   omni::Model model = omni::Model::load("OmniDeBERTa-300M-A115M-Base-q8_0.gguf");
//
//   std::vector<float> a = model.embed("two cats on a blanket");
//   std::vector<float> b = model.embed(omni::loadImage("cats.png"));
//   float score = omni::similarity(a, b);
//
//   std::string caption = model.describe(omni::loadImage("cats.png"));
//   std::string text = model.transcribe(omni::loadWav("speech.wav"));
//   omni::Segmentation mask = model.segment(omni::loadImage("cats.png"), "the cat on the left");
//   std::vector<omni::Prediction> words = model.fillMask("Paris is the [MASK] of France.")[0];
//
// A sample is one input of the model: a text, an image, an audio clip or several of them in order
// ({"Look at this", image}). The *Batch methods run several samples in one forward pass.
// A Model is not thread-safe: one call at a time.
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

// the API of the shared library (-DBUILD_SHARED_LIBS=ON, which defines OMNI_SHARED for its users)
#ifdef OMNI_SHARED
#    if defined(_WIN32) && !defined(__MINGW32__)
#        ifdef OMNI_BUILD
#            define OMNI_API __declspec(dllexport)
#        else
#            define OMNI_API __declspec(dllimport)
#        endif
#    else
#        define OMNI_API __attribute__ ((visibility ("default")))
#    endif
#else
#    define OMNI_API
#endif

namespace omni {

// omnideberta.format_version of the GGUF files this library reads
// the same number as scripts/convert.py FORMAT_VERSION
constexpr uint32_t FORMAT_VERSION = 1;

enum class Device {
    CPU,
    CUDA, // needs ggml built with GGML_CUDA=ON
    BLAS, // needs ggml built with GGML_BLAS=ON (on macOS by default: Accelerate)
    METAL // needs ggml built with GGML_METAL=ON (on macOS by default)
};

// type of the converted weights (scripts/convert.py --ftype fp32|fp16|q8_0): the matrices in it, the rest f32
enum class FType {
    FP32,
    FP16,
    Q8_0
};

enum class Modality {
    TEXT,
    IMAGE,
    AUDIO
};

// the marker every sequence starts with (after [CLS]); one task per batch, as OmniDebertaProcessor(task=...)
enum class Task {
    EMBED,      // [EMBED], task=None: sequence embedding; the [MASK] tokens of the text get mask_logits
    DESCRIBE,   // [DESCRIBE]: text of an image / audio (generation)
    TRANSCRIBE, // [TRANSCRIBE]: transcript of an audio clip (generation)
    SEGMENT     // [SEGMENT]: referring segmentation of one image per sample
};

inline std::string to_string(Device device) {
    switch (device) {
        case Device::CPU: return "cpu";
        case Device::CUDA: return "cuda";
        case Device::BLAS: return "blas";
        case Device::METAL: return "metal";
        default: throw std::invalid_argument("Unknown Device");
    }
}

inline std::string to_string(FType ftype) {
    switch (ftype) {
        case FType::FP32: return "fp32";
        case FType::FP16: return "fp16";
        case FType::Q8_0: return "q8_0";
        default: throw std::invalid_argument("Unknown FType");
    }
}

inline std::string to_string(Modality modality) {
    switch (modality) {
        case Modality::TEXT: return "text";
        case Modality::IMAGE: return "image";
        case Modality::AUDIO: return "audio";
        default: throw std::invalid_argument("Unknown Modality");
    }
}

inline std::string to_string(Task task) {
    switch (task) {
        case Task::EMBED: return "embed";
        case Task::DESCRIBE: return "describe";
        case Task::TRANSCRIBE: return "transcribe";
        case Task::SEGMENT: return "segment";
        default: throw std::invalid_argument("Unknown Task");
    }
}

inline Task taskFromString(const std::string& str) {
    if (str == "embed") return Task::EMBED;
    if (str == "describe") return Task::DESCRIBE;
    if (str == "transcribe") return Task::TRANSCRIBE;
    if (str == "segment") return Task::SEGMENT;
    throw std::invalid_argument("Unknown task: " + str);
}

struct Image {
    int width = 0;
    int height = 0;
    int channels = 0; // 1 (gray), 3 (RGB) or 4 (RGBA)
    std::vector<uint8_t> pixels; // decoded, HWC
};

struct Audio {
    int sampling_rate = 0; // the model's (16 kHz for the released checkpoints); resample before
    std::vector<float> waveform; // mono, [-1, 1]
};

// PNG / JPEG (stb_image)
OMNI_API Image loadImage(const std::string& path);

// mono 16-bit PCM WAV
OMNI_API Audio loadWav(const std::string& path);

struct Part {
    Modality type = Modality::TEXT;
    std::string text;
    Image image;
    Audio audio;

    Part() = default;
    Part(const char* text) : type(Modality::TEXT), text(text) {}
    Part(const std::string& text) : type(Modality::TEXT), text(text) {}
    Part(const Image& image) : type(Modality::IMAGE), image(image) {}
    Part(const Audio& audio) : type(Modality::AUDIO), audio(audio) {}
};

struct Sample {
    std::vector<Part> parts;

    Sample() = default;
    Sample(const char* text) : parts{Part(text)} {}
    Sample(const std::string& text) : parts{Part(text)} {}
    Sample(const Image& image) : parts{Part(image)} {}
    Sample(const Audio& audio) : parts{Part(audio)} {}
    Sample(std::initializer_list<Part> parts) : parts(parts) {}
    Sample(std::vector<Part> parts) : parts(std::move(parts)) {}
};

// a box in pixels of the input image: (x0, y0) top left, (x1, y1) bottom right
struct Box {
    float x0 = 0, y0 = 0, x1 = 0, y1 = 0;
    float score = 0; // probability of the patch the box comes from
};

// the image is split into grid x grid patches (the model sees it resized to a square)
struct Segmentation {
    int width = 0;  // of the input image
    int height = 0;
    int grid = 0;   // patches per side
    std::vector<float> logits; // [grid * grid], row-major
    std::vector<bool> mask;    // [grid * grid], logit > threshold
    std::vector<Box> boxes;    // one per instance, best first; empty for the checkpoints without the box head

    // the mask at a pixel of the input image
    bool at(int x, int y) const {
        if (x < 0 || y < 0 || x >= width || y >= height) return false;
        return mask[(size_t)(y * grid / height) * grid + x * grid / width];
    }
};

// a word for a [MASK]
struct Prediction {
    std::string token;
    int32_t id = 0;
    float score = 0; // softmax probability
};

// cosine similarity of two embeddings (they are L2-normalized: the dot product)
inline float similarity(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) throw std::invalid_argument("similarity: embeddings of different sizes");
    float dot = 0.0f;
    for (size_t i = 0; i < a.size(); i++) dot += a[i] * b[i];
    return dot;
}

struct Options {
    Device device = Device::CPU;
    std::vector<Modality> modalities; // the modalities to load, text always; none: all of config.json
    int n_threads = 0; // CPU threads, 0: the ggml default
};

// low level: one batch, one task (Model::run)
struct Input {
    std::vector<Sample> samples;
    Task task = Task::EMBED;
};

struct Tensor {
    std::vector<int64_t> shape; // row-major: ggml ne[3], ne[2], ne[1], ne[0]
    std::vector<float> data;
};

// raw outputs of the forward pass, by name: "last_hidden_state", "pooler_output", "mask_logits", "logits",
// "pred_boxes", "sequences", "scores"
struct Outputs {
    std::map<std::string, Tensor> tensors;

    const Tensor& get(const std::string& name) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) {
            throw std::runtime_error("Outputs: no output " + name);
        }
        return it->second;
    }
};

struct Result {
    std::vector<float> embedding; // embed: L2-normalized pooler_output
    std::vector<float> segment_logits; // [patches]
    std::vector<bool> segment_mask;
    std::vector<float> segment_boxes; // [patches, 4], (x0, y0, x1, y1) in pixels of the model input
    std::string text; // describe / transcribe
};

// where the time of a Model::run went: measured only by the library built with -DOMNI_TIMINGS=ON, zeros otherwise
struct Timings {
    double preprocess_ms = 0;  // tokenizer, image resize, log-mel features
    double forward_ms = 0;     // the forward pass of the graph, inputs and outputs copied (describe / transcribe: the generation loop)
    double postprocess_ms = 0; // embeddings, masks, decoded text
};

struct Results {
    std::vector<Result> samples;
    Outputs outputs;
    Timings timings;
};

enum class LogLevel {
    DEBUG,
    INFO,
    WARN,
    ERROR
};

// where the messages of the library and of ggml go (one callback for the process: it sets ggml_log_set), the text as
// ggml gives it, a line ends with '\n'; nullptr: stderr without the debug messages of ggml, the default. A callback
// that does nothing silences them. Set it before Model::load, not during a call
using LogCallback = std::function<void(LogLevel level, const std::string& text)>;
OMNI_API void setLogCallback(LogCallback callback);

class OMNI_API Model {
public:
    // path: the .gguf file of scripts/convert.py (the weights, the configs and the tokenizer of a checkpoint)
    static Model load(const std::string& path, const Options& options = {});

    Model(Model&&) noexcept;
    Model& operator=(Model&&) noexcept;
    ~Model();

    // L2-normalized embedding (every checkpoint)
    std::vector<float> embed(const Sample& sample);
    std::vector<std::vector<float>> embedBatch(const std::vector<Sample>& samples);

    // text of an image or an audio clip (the checkpoints with the LM head and generation_config.json)
    std::string describe(const Sample& sample);
    std::vector<std::string> describeBatch(const std::vector<Sample>& samples);

    // transcript of an audio clip (the checkpoints with the LM head and generation_config.json)
    std::string transcribe(const Sample& sample);
    std::vector<std::string> transcribeBatch(const std::vector<Sample>& samples);

    // the patches of the image the query refers to (the checkpoints with the segmentation head);
    // threshold: mask logit (0: probability 0.5); every sample of the batch: one image and the query
    Segmentation segment(const Image& image, const std::string& query, float threshold = 0.0f);
    std::vector<Segmentation> segmentBatch(const std::vector<Sample>& samples, float threshold = 0.0f);

    // the top_k words for every [MASK] of the sample, in order (the checkpoints with the LM head)
    std::vector<std::vector<Prediction>> fillMask(const Sample& sample, int top_k = 5);
    std::vector<std::vector<std::vector<Prediction>>> fillMaskBatch(const std::vector<Sample>& samples, int top_k = 5);

    bool supports(Task task) const;
    bool supportsFillMask() const;

    // the type of the weights of the loaded file
    FType ftype() const;

    // low level: one forward pass (describe / transcribe: the generation loop) with the raw outputs (and the
    // timings, built with -DOMNI_TIMINGS=ON)
    Results run(const Input& input, float threshold = 0.0f);

    // token ids (e.g. the argmax of mask_logits) -> text
    std::string decode(const std::vector<int32_t>& ids, bool skip_special_tokens = true);

private:
    struct Impl;
    explicit Model(std::unique_ptr<Impl> impl);

    std::unique_ptr<Impl> m_impl;
};

} // namespace omni
