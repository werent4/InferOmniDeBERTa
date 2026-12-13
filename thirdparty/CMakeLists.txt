add_subdirectory(cJSON)
# only its Rust tokenizer (tokenizers_c): EXCLUDE_FROM_ALL leaves out the C++ wrapper with sentencepiece, abseil and
# msgpack, which nothing links
add_subdirectory(tokenizers-cpp EXCLUDE_FROM_ALL)
add_subdirectory(ggml)