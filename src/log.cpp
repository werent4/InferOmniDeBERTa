#include "log.h"
#include "ggml.h"
#include <cstdarg>
#include <cstdio>
#include <string>
#include <utility>

namespace omni {

namespace {

LogCallback g_callback; // empty: stderr

// the messages of ggml to the callback, or to stderr without the debug ones;
// GGML_LOG_LEVEL_CONT continues the line of the message before
void ggmlLog(ggml_log_level level, const char* text, void* /*user_data*/) {
    static LogLevel last = LogLevel::INFO;
    switch (level) {
        case GGML_LOG_LEVEL_DEBUG: last = LogLevel::DEBUG; break;
        case GGML_LOG_LEVEL_INFO: last = LogLevel::INFO; break;
        case GGML_LOG_LEVEL_WARN: last = LogLevel::WARN; break;
        case GGML_LOG_LEVEL_ERROR: last = LogLevel::ERROR; break;
        default: break; // NONE, CONT: the level of the message before
    }
    if (g_callback) g_callback(last, text);
    else if (last != LogLevel::DEBUG) fputs(text, stderr);
}

} // namespace

void initLog() {
    ggml_log_set(ggmlLog, nullptr);
}

void setLogCallback(LogCallback callback) {
    g_callback = std::move(callback);
    initLog();
}

void logMessage(LogLevel level, const char* format, ...) {
    va_list args;
    va_start(args, format);
    va_list args_copy;
    va_copy(args_copy, args);
    const int size = vsnprintf(nullptr, 0, format, args);
    va_end(args);
    std::string text(size > 0 ? size : 0, '\0');
    vsnprintf(text.data(), text.size() + 1, format, args_copy);
    va_end(args_copy);

    if (g_callback) g_callback(level, text);
    else fputs(text.c_str(), stderr);
}

} // namespace omni
