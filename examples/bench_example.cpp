#include "common.h"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <sstream>

// One input (a .txt text, an image or a .wav clip, made by `python benchmarks/bench_onnx.py inputs`), embedded
// `--repeats` times after a warm-up run, in a model loaded for that modality only; `--batch N` runs N copies of it in
// one call.
// Prints one JSON line:
//   ms, forward_ms: the median of the whole call (preprocessing included) and of the forward pass of the graph alone,
//   for the whole batch; preprocess_ms: the median of the preprocessing (Results::timings.preprocess_ms)
//   load_s: the seconds to load the model
//   load_peak_mb, run_peak_mb: the peak RSS while loading / while running, minus the RSS before loading
//   steady_mb: the Pss after the runs minus the Pss before loading (what the loaded model keeps)
// --dump <file.npy> saves the embedding for `python benchmarks/bench_onnx.py compare`.

// MB of a field of /proc/self/status (VmRSS now, VmHWM the peak) or /proc/self/smaps_rollup (Pss), Linux
static double memoryMb(const std::string& file, const std::string& field) {
    std::ifstream status(file);
    std::string line;
    while (std::getline(status, line)) {
        if (line.rfind(field + ":", 0) == 0)
            return std::stod(line.substr(field.size() + 1)) / 1024.0; // kB
    }
    return -1.0;
}
static double rssMb() { return memoryMb("/proc/self/status", "VmRSS"); }
static double peakMb() { return memoryMb("/proc/self/status", "VmHWM"); }
static double pssMb() { return memoryMb("/proc/self/smaps_rollup", "Pss"); }

// resets VmHWM to the current RSS (Linux >= 4.0)
static void resetPeakMemory() {
    std::ofstream("/proc/self/clear_refs") << "5";
}

static double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    const size_t n = values.size();
    return n % 2 ? values[n / 2] : (values[n / 2 - 1] + values[n / 2]) / 2.0;
}

static void saveNpy(const std::string& path, const std::vector<float>& row) {
    std::string header = "{'descr': '<f4', 'fortran_order': False, 'shape': (1, " + std::to_string(row.size()) + "), }";
    header += std::string((64 - (10 + header.size() + 1) % 64) % 64, ' ') + "\n";
    std::ofstream f(path, std::ios::binary);
    f.write("\x93NUMPY\x01\x00", 8);
    const uint16_t length = (uint16_t)header.size();
    f.write((const char*)&length, 2);
    f << header;
    f.write((const char*)row.data(), row.size() * sizeof(float));
    if (!f) throw std::runtime_error("cannot write " + path);
}

static bool endsWith(const std::string& s, const std::string& suffix) {
    return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

int main(int argc, char* argv[]) {
    const omni::FType ftype = takeFType(argc, argv);
    const int threads = std::stoi(takeOption(argc, argv, "--threads", "0"));
    const int repeats = std::stoi(takeOption(argc, argv, "--repeats", "20"));
    const int batch = std::stoi(takeOption(argc, argv, "--batch", "1"));
    const std::string dump = takeOption(argc, argv, "--dump", "");
    if (argc < 3) {
        std::cerr << "Usage: bench_example <model_path> <input: .txt | .png / .jpg | .wav> [device=cpu|cuda|blas]"
                     " [--ftype fp32|fp16|q8_0] [--threads N] [--repeats N] [--batch N] [--dump file.npy]\n";
        return 1;
    }
    const std::string input_path = argv[2];

    omni::Options options;
    options.ftype = ftype;
    options.n_threads = threads;
    options.device = (argc >= 4) ? parseDevice(argv[3]) : omni::Device::CPU;

    omni::Input input;
    if (endsWith(input_path, ".txt")) {
        std::ifstream f(input_path);
        std::stringstream text;
        text << f.rdbuf();
        std::string s = text.str();
        while (!s.empty() && (s.back() == '\n' || s.back() == ' ')) s.pop_back();
        input.samples = {s};
        options.modalities = {omni::Modality::TEXT};
    } else if (endsWith(input_path, ".wav")) {
        input.samples = {omni::loadWav(input_path)};
        options.modalities = {omni::Modality::TEXT, omni::Modality::AUDIO};
    } else {
        input.samples = {omni::loadImage(input_path)};
        options.modalities = {omni::Modality::TEXT, omni::Modality::IMAGE};
    }
    input.samples.resize(batch, input.samples[0]);

    resetPeakMemory();
    const double rss_base = rssMb();
    const double pss_base = pssMb();
    const auto load_start = std::chrono::steady_clock::now();
    omni::Model model = omni::Model::load(argv[1], options);
    const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - load_start).count();
    const double load_peak = peakMb() - rss_base;

    resetPeakMemory();
    omni::Results results = model.run(input); // warm-up
    if (results.timings.forward_ms <= 0.0) {
        std::cerr << "bench_example reads Results::timings: build with -DOMNI_TIMINGS=ON\n";
        return 1;
    }
    std::vector<double> total, forward, preprocess;
    for (int r = 0; r < repeats; r++) {
        const auto start = std::chrono::steady_clock::now();
        results = model.run(input);
        total.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
        forward.push_back(results.timings.forward_ms);
        preprocess.push_back(results.timings.preprocess_ms);
    }
    const double run_peak = peakMb() - rss_base;
    const double steady = pssMb() - pss_base;

    if (!dump.empty()) saveNpy(dump, results.samples[0].embedding);

    const std::string name = input_path.substr(input_path.find_last_of('/') + 1);
    char line[640];
    snprintf(line, sizeof(line),
        "{\"engine\": \"omnideberta\", \"variant\": \"%s\", \"device\": \"%s\", \"threads\": %d, \"batch\": %d, \"input\": \"%s\", "
        "\"ms\": %.1f, \"forward_ms\": %.1f, \"preprocess_ms\": %.2f, \"load_s\": %.2f, \"load_peak_mb\": %.0f, \"run_peak_mb\": %.0f, \"steady_mb\": %.0f}",
        omni::to_string(ftype).c_str(), omni::to_string(options.device).c_str(), threads, batch, name.c_str(),
        median(total), median(forward), median(preprocess), load_s, load_peak, run_peak, steady);
    std::cout << line << "\n";
    return 0;
}
