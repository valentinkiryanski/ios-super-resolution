cmake_minimum_required(VERSION 3.20)
project(handheld_sr LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Default to an optimized build for single-config generators (NMAKE/Ninja).
# This avoids the MSVC "/RTC1 + /O2 incompatible" error that occurs when a Debug
# config is combined with forced optimization flags.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Reuse the exact portable core (and GPU) sources from the Android port.
set(CPP_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/../android/app/src/main/cpp)

if(MSVC)
    add_compile_definitions(_CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
    # Optimize our own targets without disturbing third-party flags (LibRaw).
    add_compile_options($<$<CONFIG:Release>:/O2>)
else()
    add_compile_options(-O3)
endif()

# ---------------------------------------------------------------------------
# LibRaw (DNG/RAW decoding). FetchContent by default; or vcpkg/system LibRaw
# with -DUSE_LIBRAW_VCPKG=ON.
# ---------------------------------------------------------------------------
option(USE_LIBRAW "Enable DNG/RAW decoding via LibRaw" ON)
option(USE_LIBRAW_VCPKG "Use a vcpkg/system LibRaw instead of FetchContent" OFF)

set(HAVE_LR 0)
if(USE_LIBRAW)
    if(USE_LIBRAW_VCPKG)
        find_package(libraw CONFIG QUIET)
        if(libraw_FOUND)
            set(HAVE_LR 1)
        endif()
    else()
        include(FetchContent)
        set(ENABLE_OPENMP OFF CACHE BOOL "" FORCE)
        set(ENABLE_LCMS   OFF CACHE BOOL "" FORCE)
        set(ENABLE_EXAMPLES OFF CACHE BOOL "" FORCE)
        set(ENABLE_RAWSPEED OFF CACHE BOOL "" FORCE)
        set(ENABLE_JASPER OFF CACHE BOOL "" FORCE)
        set(ENABLE_JPEG   OFF CACHE BOOL "" FORCE)
        set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
        FetchContent_Declare(libraw_src
                GIT_REPOSITORY https://github.com/LibRaw/LibRaw.git GIT_TAG 0.21.2)
        FetchContent_MakeAvailable(libraw_src)
        set(LIBRAW_PATH ${libraw_src_SOURCE_DIR} CACHE PATH "" FORCE)
        FetchContent_Declare(libraw
                GIT_REPOSITORY https://github.com/LibRaw/LibRaw-cmake.git GIT_TAG master)
        FetchContent_MakeAvailable(libraw)
        set(HAVE_LR 1)
    endif()
endif()

# ---------------------------------------------------------------------------
# Vulkan compute merge (optional) — works on AMD Radeon via the AMD driver.
# ---------------------------------------------------------------------------
option(USE_VULKAN "Enable the Vulkan compute merge backend" ON)

set(HAVE_VK 0)
set(GPU_SOURCES "")
if(USE_VULKAN)
    find_package(Vulkan)
    if(Vulkan_FOUND AND Vulkan_GLSLC_EXECUTABLE)
        set(SPV_INC ${CMAKE_CURRENT_BINARY_DIR}/accumulate.inc)
        set(SPV_HDR ${CMAKE_CURRENT_BINARY_DIR}/accumulate_spv.h)
        set(SHADER  ${CPP_ROOT}/gpu/shaders/accumulate.comp)
        add_custom_command(
                OUTPUT ${SPV_HDR}
                COMMAND ${Vulkan_GLSLC_EXECUTABLE} -O -mfmt=c ${SHADER} -o ${SPV_INC}
                COMMAND ${CMAKE_COMMAND} -DINC=${SPV_INC} -DHDR=${SPV_HDR}
                        -P ${CPP_ROOT}/gpu/wrap_spv.cmake
                DEPENDS ${SHADER}
                COMMENT "Compiling accumulate.comp -> SPIR-V header")
        set(GPU_SOURCES ${CPP_ROOT}/gpu/vk_context.cpp ${CPP_ROOT}/gpu/gpu_merge.cpp ${SPV_HDR})
        set(HAVE_VK 1)
    else()
        message(WARNING "Vulkan backend disabled (Vulkan SDK / glslc not found)")
    endif()
endif()

# ---------------------------------------------------------------------------
# Shared core library (used by both the CLI and the GUI).
# ---------------------------------------------------------------------------
add_library(hhsr_core STATIC
        ${CPP_ROOT}/core/grey_pyramid.cpp
        ${CPP_ROOT}/core/align.cpp
        ${CPP_ROOT}/core/robustness.cpp
        ${CPP_ROOT}/core/kernels.cpp
        ${CPP_ROOT}/core/merge.cpp
        ${CPP_ROOT}/core/pipeline.cpp
        ${CPP_ROOT}/core/raw_io.cpp
        ${CPP_ROOT}/core/dng_writer.cpp
        ${GPU_SOURCES}
)
target_include_directories(hhsr_core PUBLIC ${CPP_ROOT} ${CMAKE_CURRENT_BINARY_DIR})

find_package(Threads REQUIRED)
target_link_libraries(hhsr_core PUBLIC Threads::Threads)

if(HAVE_LR)
    target_compile_definitions(hhsr_core PRIVATE HAVE_LIBRAW=1)
    if(USE_LIBRAW_VCPKG)
        target_link_libraries(hhsr_core PUBLIC libraw::raw)
    else()
        target_include_directories(hhsr_core PRIVATE ${libraw_src_SOURCE_DIR})
        if(TARGET raw_r)
            target_link_libraries(hhsr_core PUBLIC raw_r)
        elseif(TARGET raw)
            target_link_libraries(hhsr_core PUBLIC raw)
        elseif(TARGET libraw)
            target_link_libraries(hhsr_core PUBLIC libraw)
        endif()
    endif()
endif()

if(HAVE_VK)
    target_compile_definitions(hhsr_core PRIVATE HHSR_USE_VULKAN=1)
    target_link_libraries(hhsr_core PUBLIC Vulkan::Vulkan)
endif()

# ---------------------------------------------------------------------------
# Command-line tool.
# ---------------------------------------------------------------------------
add_executable(handheld_sr main.cpp)
target_link_libraries(handheld_sr PRIVATE hhsr_core)

# ---------------------------------------------------------------------------
# Native Win32 GUI (Windows only).
# ---------------------------------------------------------------------------
if(WIN32)
    add_executable(handheld_sr_gui WIN32 gui_win32.cpp)
    target_link_libraries(handheld_sr_gui PRIVATE hhsr_core comctl32 comdlg32)
endif()
