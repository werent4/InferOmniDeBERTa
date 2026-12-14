// nanobind bindings of omni::Model (inferomnideberta._core). The Python package normalizes the inputs: a sample is a
// list of parts, a part is a str, a uint8 HxWxC array or a (float32 waveform, sampling_rate) tuple
#include "omnideberta.h"
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <cstdint>
#include <initializer_list>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace nb = nanobind;

namespace {

using ImageArray = nb::ndarray<const uint8_t, nb::ndim<3>, nb::c_contig, nb::device::cpu>;
using WaveformArray = nb::ndarray<const float, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

// a Model is not thread-safe: one call at a time, with the GIL released during it
struct PyModel {
    omni::Model model;
    std::mutex mutex;

    explicit PyModel(omni::Model model) : model(std::move(model)) {}
};

omni::Device deviceFromString(const std::string& str) {
    if (str == "cpu") return omni::Device::CPU;
    if (str == "cuda") return omni::Device::CUDA;
    if (str == "blas") return omni::Device::BLAS;
    if (str == "metal") return omni::Device::METAL;
    throw std::invalid_argument("Unknown device: " + str + ". Use 'cpu', 'cuda', 'blas' or 'metal'");
}

omni::Modality modalityFromString(const std::string& str) {
    if (str == "text") return omni::Modality::TEXT;
    if (str == "image") return omni::Modality::IMAGE;
    if (str == "audio") return omni::Modality::AUDIO;
    throw std::invalid_argument("Unknown modality: " + str + ". Use 'text', 'image' or 'audio'");
}

// numpy array that takes ownership of the vector; needs the GIL
template <typename T>
nb::ndarray<nb::numpy, T> toNumpy(std::vector<T>&& values, std::initializer_list<size_t> shape) {
    auto* data = new std::vector<T>(std::move(values));
    nb::capsule owner(data, [](void* p) noexcept { delete (std::vector<T>*)p; });
    return nb::ndarray<nb::numpy, T>(data->data(), shape, owner);
}

// std::vector<bool> has no data(), so copy it
nb::ndarray<nb::numpy, bool> maskToNumpy(const std::vector<bool>& mask, std::initializer_list<size_t> shape) {
    bool* data = new bool[mask.size()];
    for (size_t i = 0; i < mask.size(); i++) data[i] = mask[i];
    nb::capsule owner(data, [](void* p) noexcept { delete[] (bool*)p; });
    return nb::ndarray<nb::numpy, bool>(data, shape, owner);
}

omni::Image toImage(nb::handle obj) {
    ImageArray pixels;
    if (!nb::try_cast(obj, pixels, false)) {
        throw nb::type_error("expected an image as a C-contiguous uint8 array [height, width, channels]");
    }
    omni::Image image;
    image.height = (int)pixels.shape(0);
    image.width = (int)pixels.shape(1);
    image.channels = (int)pixels.shape(2);
    image.pixels.assign(pixels.data(), pixels.data() + pixels.size());
    return image;
}

omni::Part toPart(nb::handle obj) {
    if (nb::isinstance<nb::str>(obj)) {
        return omni::Part(nb::cast<std::string>(obj));
    }
    if (nb::isinstance<nb::tuple>(obj)) {
        nb::tuple pair = nb::borrow<nb::tuple>(obj);
        WaveformArray waveform;
        if (pair.size() != 2 || !nb::try_cast(pair[0], waveform, false)) {
            throw nb::type_error("expected audio as (C-contiguous float32 waveform [samples], sampling_rate)");
        }
        omni::Audio audio;
        audio.sampling_rate = nb::cast<int>(pair[1]);
        audio.waveform.assign(waveform.data(), waveform.data() + waveform.size());
        return omni::Part(audio);
    }
    return omni::Part(toImage(obj));
}

omni::Sample toSample(nb::handle obj) {
    omni::Sample sample;
    for (nb::handle part : obj) sample.parts.push_back(toPart(part));
    return sample;
}

std::vector<omni::Sample> toSamples(nb::handle obj) {
    std::vector<omni::Sample> samples;
    for (nb::handle sample : obj) samples.push_back(toSample(sample));
    return samples;
}

// (width, height, grid, logits [grid, grid], mask [grid, grid], [(x0, y0, x1, y1, score)])
nb::tuple toPython(omni::Segmentation&& segmentation) {
    const size_t grid = (size_t)segmentation.grid;
    nb::list boxes;
    for (const omni::Box& box : segmentation.boxes) {
        boxes.append(nb::make_tuple(box.x0, box.y0, box.x1, box.y1, box.score));
    }
    return nb::make_tuple(segmentation.width, segmentation.height, segmentation.grid,
                          toNumpy(std::move(segmentation.logits), {grid, grid}),
                          maskToNumpy(segmentation.mask, {grid, grid}), boxes);
}

// [[(token, id, score)] for every [MASK]]
nb::list toPython(const std::vector<std::vector<omni::Prediction>>& masks) {
    nb::list out;
    for (const auto& predictions : masks) {
        nb::list words;
        for (const omni::Prediction& prediction : predictions) {
            words.append(nb::make_tuple(prediction.token, prediction.id, prediction.score));
        }
        out.append(words);
    }
    return out;
}

} // namespace

NB_MODULE(_core, m) {
    m.attr("__version__") = OMNI_VERSION;
    m.attr("FORMAT_VERSION") = omni::FORMAT_VERSION;
    nb::class_<PyModel>(m, "Model")
        .def("__init__", [](PyModel* self, const std::string& path, const std::string& device,
                            const std::vector<std::string>& modalities, int n_threads) {
            omni::Options options;
            options.device = deviceFromString(device);
            for (const std::string& modality : modalities) options.modalities.push_back(modalityFromString(modality));
            options.n_threads = n_threads;
            nb::gil_scoped_release release;
            new (self) PyModel(omni::Model::load(path, options));
        }, nb::arg("path"), nb::arg("device") = "cpu", nb::arg("modalities") = std::vector<std::string>{},
           nb::arg("n_threads") = 0)
        .def("embed", [](PyModel& self, nb::handle obj) {
            omni::Sample sample = toSample(obj);
            std::vector<float> embedding;
            {
                nb::gil_scoped_release release;
                std::lock_guard<std::mutex> lock(self.mutex);
                embedding = self.model.embed(sample);
            }
            const size_t dim = embedding.size();
            return toNumpy(std::move(embedding), {dim});
        })
        .def("embed_batch", [](PyModel& self, nb::handle obj) {
            std::vector<omni::Sample> samples = toSamples(obj);
            std::vector<std::vector<float>> embeddings;
            {
                nb::gil_scoped_release release;
                std::lock_guard<std::mutex> lock(self.mutex);
                embeddings = self.model.embedBatch(samples);
            }
            const size_t dim = embeddings.empty() ? 0 : embeddings[0].size();
            std::vector<float> data;
            data.reserve(embeddings.size() * dim);
            for (const auto& embedding : embeddings) data.insert(data.end(), embedding.begin(), embedding.end());
            return toNumpy(std::move(data), {embeddings.size(), dim});
        })
        .def("describe", [](PyModel& self, nb::handle obj) {
            omni::Sample sample = toSample(obj);
            nb::gil_scoped_release release;
            std::lock_guard<std::mutex> lock(self.mutex);
            return self.model.describe(sample);
        })
        .def("describe_batch", [](PyModel& self, nb::handle obj) {
            std::vector<omni::Sample> samples = toSamples(obj);
            nb::gil_scoped_release release;
            std::lock_guard<std::mutex> lock(self.mutex);
            return self.model.describeBatch(samples);
        })
        .def("transcribe", [](PyModel& self, nb::handle obj) {
            omni::Sample sample = toSample(obj);
            nb::gil_scoped_release release;
            std::lock_guard<std::mutex> lock(self.mutex);
            return self.model.transcribe(sample);
        })
        .def("transcribe_batch", [](PyModel& self, nb::handle obj) {
            std::vector<omni::Sample> samples = toSamples(obj);
            nb::gil_scoped_release release;
            std::lock_guard<std::mutex> lock(self.mutex);
            return self.model.transcribeBatch(samples);
        })
        .def("segment", [](PyModel& self, nb::handle image_obj, const std::string& query, float threshold) {
            omni::Image image = toImage(image_obj);
            omni::Segmentation segmentation;
            {
                nb::gil_scoped_release release;
                std::lock_guard<std::mutex> lock(self.mutex);
                segmentation = self.model.segment(image, query, threshold);
            }
            return toPython(std::move(segmentation));
        }, nb::arg("image"), nb::arg("query"), nb::arg("threshold") = 0.0f)
        .def("segment_batch", [](PyModel& self, nb::handle obj, float threshold) {
            std::vector<omni::Sample> samples = toSamples(obj);
            std::vector<omni::Segmentation> segmentations;
            {
                nb::gil_scoped_release release;
                std::lock_guard<std::mutex> lock(self.mutex);
                segmentations = self.model.segmentBatch(samples, threshold);
            }
            nb::list out;
            for (omni::Segmentation& segmentation : segmentations) out.append(toPython(std::move(segmentation)));
            return out;
        }, nb::arg("samples"), nb::arg("threshold") = 0.0f)
        .def("fill_mask", [](PyModel& self, nb::handle obj, int top_k) {
            omni::Sample sample = toSample(obj);
            std::vector<std::vector<omni::Prediction>> masks;
            {
                nb::gil_scoped_release release;
                std::lock_guard<std::mutex> lock(self.mutex);
                masks = self.model.fillMask(sample, top_k);
            }
            return toPython(masks);
        }, nb::arg("sample"), nb::arg("top_k") = 5)
        .def("fill_mask_batch", [](PyModel& self, nb::handle obj, int top_k) {
            std::vector<omni::Sample> samples = toSamples(obj);
            std::vector<std::vector<std::vector<omni::Prediction>>> batch;
            {
                nb::gil_scoped_release release;
                std::lock_guard<std::mutex> lock(self.mutex);
                batch = self.model.fillMaskBatch(samples, top_k);
            }
            nb::list out;
            for (const auto& masks : batch) out.append(toPython(masks));
            return out;
        }, nb::arg("samples"), nb::arg("top_k") = 5)
        .def("supports", [](PyModel& self, const std::string& task) {
            return self.model.supports(omni::taskFromString(task));
        })
        .def("supports_fill_mask", [](PyModel& self) {
            return self.model.supportsFillMask();
        })
        .def_prop_ro("ftype", [](PyModel& self) {
            return omni::to_string(self.model.ftype());
        })
        .def("decode", [](PyModel& self, const std::vector<int32_t>& ids, bool skip_special_tokens) {
            // release the GIL before locking: a call holding the mutex may need the GIL in the log callback
            nb::gil_scoped_release release;
            std::lock_guard<std::mutex> lock(self.mutex);
            return self.model.decode(ids, skip_special_tokens);
        }, nb::arg("ids"), nb::arg("skip_special_tokens") = true);

    m.def("load_image", [](const std::string& path) {
        omni::Image image = omni::loadImage(path);
        const size_t height = (size_t)image.height, width = (size_t)image.width, channels = (size_t)image.channels;
        return toNumpy(std::move(image.pixels), {height, width, channels});
    });

    m.def("load_wav", [](const std::string& path) {
        omni::Audio audio = omni::loadWav(path);
        const size_t samples = audio.waveform.size();
        return nb::make_tuple(toNumpy(std::move(audio.waveform), {samples}), audio.sampling_rate);
    });

    // callback(level, text), level 0..3 = debug, info, warn, error; None restores stderr. ggml may call it from its
    // own threads, so it takes the GIL. Must be reset before the interpreter exits (the package does it atexit)
    m.def("set_log_callback", [](nb::object callback) {
        if (callback.is_none()) {
            omni::setLogCallback(nullptr);
            return;
        }
        omni::setLogCallback([callback = std::move(callback)](omni::LogLevel level, const std::string& text) {
            nb::gil_scoped_acquire acquire;
            try {
                callback((int)level, text);
            } catch (nb::python_error& e) {
                // an exception must not unwind through ggml
                e.discard_as_unraisable("inferomnideberta log callback");
            }
        });
    }, nb::arg("callback").none());
}
