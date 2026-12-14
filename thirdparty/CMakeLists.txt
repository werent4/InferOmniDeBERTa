add_subdirectory(cJSON)
add_subdirectory(ggml)

# tokenizers_c: only the Rust tokenizer of tokenizers-cpp (its rust/ crate), built by cargo. Not its CMakeLists.txt:
# that one also configures the C++ wrapper with sentencepiece, which downloads abseil
if (DEFINED ENV{CARGO_HOME})
    set(CARGO_HOME "$ENV{CARGO_HOME}")
elseif (CMAKE_HOST_WIN32)
    set(CARGO_HOME "$ENV{USERPROFILE}/.cargo")
else()
    set(CARGO_HOME "$ENV{HOME}/.cargo")
endif()
find_program(CARGO_EXECUTABLE cargo HINTS "${CARGO_HOME}" PATH_SUFFIXES bin REQUIRED)

set(TOKENIZERS_C_TARGET_DIR ${CMAKE_CURRENT_BINARY_DIR}/tokenizers_c)
if (WIN32)
    set(TOKENIZERS_C_LIB ${TOKENIZERS_C_TARGET_DIR}/release/tokenizers_c.lib)
else()
    set(TOKENIZERS_C_LIB ${TOKENIZERS_C_TARGET_DIR}/release/libtokenizers_c.a)
endif()

add_custom_command(
    OUTPUT ${TOKENIZERS_C_LIB}
    COMMAND ${CMAKE_COMMAND} -E env CARGO_TARGET_DIR=${TOKENIZERS_C_TARGET_DIR} ${CARGO_EXECUTABLE} build --release
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/tokenizers-cpp/rust
    COMMENT "Building the Rust tokenizer (tokenizers_c)"
)
add_custom_target(tokenizers_c_build DEPENDS ${TOKENIZERS_C_LIB})

# the system libraries the Rust standard library needs (the lists of tokenizers-cpp)
add_library(tokenizers_c INTERFACE)
add_dependencies(tokenizers_c tokenizers_c_build)
target_link_libraries(tokenizers_c INTERFACE ${TOKENIZERS_C_LIB})
if (WIN32)
    target_link_libraries(tokenizers_c INTERFACE ntdll wsock32 ws2_32 Bcrypt iphlpapi userenv psapi synchronization)
elseif (APPLE)
    target_link_libraries(tokenizers_c INTERFACE "-framework Foundation" "-framework Security")
else()
    target_link_libraries(tokenizers_c INTERFACE ${CMAKE_DL_LIBS})
endif()
