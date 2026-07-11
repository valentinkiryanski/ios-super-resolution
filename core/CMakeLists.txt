cmake_minimum_required(VERSION 3.15)
project(hhsr_core CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Source files
set(SOURCES
    align.cpp
    color_matrix.cpp
    dng_writer.cpp
    fft_block_matching.cpp
    grey_pyramid.cpp
    kernels.cpp
    merge.cpp
    noise_model.cpp
    parallel.cpp
    pipeline.cpp
    pipeline_paths.cpp
    postprocess.cpp
    raw_io.cpp
    robustness.cpp
    snr_tuning.cpp
)

# Header files
set(HEADERS
    color_matrix.h
    dng_writer.h
    linalg.h
    noise_model.h
    parallel.h
    pipeline.h
    postprocess.h
    raw_io.h
    snr_tuning.h
    stages.h
    types.h
)

# Create static library
add_library(hhsr_core STATIC ${SOURCES} ${HEADERS})

# Include directories
target_include_directories(hhsr_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

# iOS specific settings
if(APPLE)
    if(IOS)
        target_compile_definitions(hhsr_core PUBLIC IOS_PLATFORM)
        set(CMAKE_OSX_ARCHITECTURES arm64)
    endif()
endif()

# Link Accelerate framework on macOS/iOS
if(APPLE)
    find_library(ACCELERATE_FRAMEWORK Accelerate)
    target_link_libraries(hhsr_core ${ACCELERATE_FRAMEWORK})
endif()
