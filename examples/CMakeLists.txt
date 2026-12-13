set(examples embeddings mixed_batch describe transcribe segment mlm)
# the benchmark reads Results::timings
if (OMNI_TIMINGS)
    list(APPEND examples bench)
endif()

foreach(example ${examples})
    add_executable(${example}_example ${example}_example.cpp)
    target_compile_definitions(${example}_example PRIVATE OMNI_ASSETS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/assets")
    target_link_libraries(${example}_example PRIVATE omnideberta)
endforeach()

# stb_image_write for the masks of the segmentation
target_include_directories(segment_example PRIVATE ${PROJECT_SOURCE_DIR}/thirdparty/stb)
