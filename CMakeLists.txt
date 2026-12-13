cmake_minimum_required(VERSION 3.20)
project(omnideberta CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(OMNI_BUILD_EXAMPLES ON CACHE BOOL "Whether to build the examples")

option(OMNI_TIMINGS "Measure the time of Model::run (Results::timings)" OFF)

# Release unless asked otherwise (single-config generators)
if (NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
    set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS "Debug" "Release" "MinSizeRel" "RelWithDebInfo")
endif()

# static by default: one library to link, no ggml / cJSON .so to ship next to it (-DBUILD_SHARED_LIBS=ON for shared);
# PIC so the static libraries can still go into a shared library (bindings)
option(BUILD_SHARED_LIBS "Build shared libraries (omnideberta, ggml, cJSON)" OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# dependencies: set before their option() calls, which keep an existing cache value
set(ENABLE_CJSON_TEST OFF CACHE BOOL "Enable building cJSON test")
set(GGML_LLAMAFILE_DEFAULT ON)
add_subdirectory(thirdparty)

add_library(omnideberta
    src/model.cpp
    src/config.cpp
    src/preprocessor.cpp
    src/postprocessor.cpp
    src/generator.cpp
    src/log.cpp
    src/ggml/runtime.cpp
    src/ggml/encoder.cpp
    src/ggml/omni_deberta.cpp
    src/ggml/deberta_layers.cpp
    src/ggml/weights.cpp
    src/ggml/embed_head.cpp
    src/ggml/segment_head.cpp
    src/ggml/lm_head.cpp
    src/utils/json_parser.cpp
    src/utils/image_utils.cpp
    src/utils/audio_utils.cpp
)

target_include_directories(omnideberta
    PUBLIC
        include/
    PRIVATE
        src/
        src/ggml/
        src/utils/
        thirdparty/tokenizers-cpp/include
        thirdparty/ggml/include
        thirdparty/cJSON
        thirdparty/stb
)

# tokenizers_c: the C API of the Rust tokenizer (src/tokenizer.h), built by cargo
target_link_libraries(omnideberta PRIVATE
    tokenizers_c
    ggml
    cjson
)

# private: Results::timings is always declared, the library fills it only with OMNI_TIMINGS
if (OMNI_TIMINGS)
    target_compile_definitions(omnideberta PRIVATE OMNI_TIMINGS)
endif()

if (OMNI_BUILD_EXAMPLES)
    add_subdirectory(examples)
endif()
