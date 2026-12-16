# the Python module inferomnideberta._core (pip install ., see pyproject.toml), omnideberta static inside it
if (BUILD_SHARED_LIBS)
    message(FATAL_ERROR "OMNI_BUILD_PYTHON: the module links omnideberta statically, set BUILD_SHARED_LIBS=OFF")
endif()

find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module OPTIONAL_COMPONENTS Development.SABIModule)
find_package(nanobind CONFIG REQUIRED)

# STABLE_ABI: one module for Python 3.12+ (abi3), ignored by the older ones; NB_STATIC: nanobind inside it
nanobind_add_module(_core STABLE_ABI NB_STATIC bindings.cpp)
target_link_libraries(_core PRIVATE omnideberta)

target_compile_definitions(_core PRIVATE OMNI_VERSION="${omnideberta_VERSION}")

# only PyInit__core is exported, nothing of the static libraries inside (ggml, cJSON, the tokenizer), which then
# cannot clash with another ggml of the process
if (UNIX AND NOT APPLE)
    target_link_options(_core PRIVATE "LINKER:--exclude-libs,ALL")
elseif (APPLE)
    target_link_options(_core PRIVATE "LINKER:-exported_symbol,_PyInit__core")
endif()

install(TARGETS _core LIBRARY DESTINATION inferomnideberta COMPONENT python)
