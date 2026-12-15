cmake_minimum_required(VERSION 3.20)
project(omnideberta VERSION 0.0.1 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
# the examples by default only in a build of this project, not under add_subdirectory / FetchContent
# (PROJECT_IS_TOP_LEVEL needs CMake 3.21)
if (CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
    set(OMNI_BUILD_EXAMPLES_DEFAULT ON)
else()
    set(OMNI_BUILD_EXAMPLES_DEFAULT OFF)
endif()
option(OMNI_BUILD_EXAMPLES "Build the examples" ${OMNI_BUILD_EXAMPLES_DEFAULT})

option(OMNI_TIMINGS "Measure the time of Model::run (Results::timings)" OFF)
# the Python module inferomnideberta._core: pip install . (pyproject.toml) sets it
option(OMNI_BUILD_PYTHON "Build the Python module (nanobind)" OFF)

# Release unless asked otherwise (single-config generators)
if (NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
    set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS "Debug" "Release" "MinSizeRel" "RelWithDebInfo")
endif()

# static by default, for CMake projects (add_subdirectory); -DBUILD_SHARED_LIBS=ON: one shared library to ship with
# omnideberta.h, the dependencies inside it. The dependencies are static either way, PIC to go into the shared one
option(BUILD_SHARED_LIBS "Build omnideberta as a shared library (the dependencies inside it)" OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# dependencies: set before their option() calls, which keep an existing cache value
set(ENABLE_CJSON_TEST OFF CACHE BOOL "Enable building cJSON test")
set(CJSON_OVERRIDE_BUILD_SHARED_LIBS ON CACHE BOOL "Override BUILD_SHARED_LIBS with CJSON_BUILD_SHARED_LIBS")
set(CJSON_BUILD_SHARED_LIBS OFF CACHE BOOL "Overrides BUILD_SHARED_LIBS if CJSON_OVERRIDE_BUILD_SHARED_LIBS is enabled")
set(GGML_LLAMAFILE_DEFAULT ON)
# ggml static: its option(BUILD_SHARED_LIBS) keeps this normal variable
set(OMNI_BUILD_SHARED ${BUILD_SHARED_LIBS})
set(BUILD_SHARED_LIBS OFF)
add_subdirectory(thirdparty)
set(BUILD_SHARED_LIBS ${OMNI_BUILD_SHARED})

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

# shared: only the API of omnideberta.h (OMNI_API) is exported, nothing of the code inside (ggml, cJSON, the tokenizer),
# which then cannot clash with another ggml of the program
if (BUILD_SHARED_LIBS)
    set_target_properties(omnideberta PROPERTIES
        C_VISIBILITY_PRESET hidden
        CXX_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN ON
    )
    target_compile_definitions(omnideberta PRIVATE OMNI_BUILD)
    target_compile_definitions(omnideberta PUBLIC  OMNI_SHARED)
    if (UNIX AND NOT APPLE)
        target_link_options(omnideberta PRIVATE "LINKER:--exclude-libs,ALL")
    endif()

    # cmake --install <build> --component omnideberta --prefix <dir>: <dir>/include/omnideberta.h and <dir>/lib
    include(GNUInstallDirs)
    set_target_properties(omnideberta PROPERTIES PUBLIC_HEADER include/omnideberta.h)
    install(TARGETS omnideberta COMPONENT omnideberta)
endif()

if (OMNI_BUILD_EXAMPLES)
    add_subdirectory(examples)
endif()

if (OMNI_BUILD_PYTHON)
    add_subdirectory(python)
endif()
