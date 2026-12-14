cmake_minimum_required(VERSION 3.24)

project(watercolor_modern LANGUAGES CXX CUDA)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# GPU architecture: override with -DCMAKE_CUDA_ARCHITECTURES=89 (4090),
# 120 (RTX PRO 6000 Blackwell), "86;89" for several, etc.
# Default 86 = RTX A6000 / RTX 3090.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
    set(CMAKE_CUDA_ARCHITECTURES 86)
endif()

option(WOW_DEBUG_TIMING "Synchronize and print timing after every stage" OFF)

find_package(CUDAToolkit REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs)
find_package(OpenMP REQUIRED COMPONENTS CXX)
find_package(ZLIB REQUIRED)

# Everything but main(), shared by the program and the test tools.
add_library(wow_core STATIC
    src/tool.cu
    src/layer.cu
    src/stroke.cu
    src/render.cu
    src/direction.cu
    src/watercolor.cu
    src/sim_state.cu
    src/sim_fused.cu
    src/png_writer.cpp
)

target_include_directories(wow_core PUBLIC ${PROJECT_SOURCE_DIR}/include)

if(WOW_DEBUG_TIMING)
    target_compile_definitions(wow_core PUBLIC WOW_DEBUG_TIMING)
endif()

# nvcc forwards host-compiler OpenMP flags via -Xcompiler.
target_compile_options(wow_core PUBLIC
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=${OpenMP_CXX_FLAGS}>
)

target_link_libraries(wow_core PUBLIC
    ${OpenCV_LIBS}
    OpenMP::OpenMP_CXX
    ZLIB::ZLIB
    CUDA::cudart
)

add_executable(watercolor src/main.cu)
target_link_libraries(watercolor PRIVATE wow_core)

# Replays one simulation layer and checks the optimized step against the
# reference kernels.
add_executable(sim_replay tools/sim_replay.cu)
target_link_libraries(sim_replay PRIVATE wow_core)

message(STATUS "OpenCV ${OpenCV_VERSION} from ${OpenCV_DIR}")
message(STATUS "CUDA ${CUDAToolkit_VERSION}, architectures: ${CMAKE_CUDA_ARCHITECTURES}")
message(STATUS "Build type: ${CMAKE_BUILD_TYPE}")
