# worker-host/CMakeLists.txt — single executable that links host code with all
# wavefront kernels.
#
# main.cu is the sole primary TU; it #includes scene.cpp / bvh.cpp / renderer.cu
# so they are NOT listed as separate sources here (would cause double-definition).
# display_kernels.cu, window.cpp, and the worker-kernels/*.cu files compile as
# their own TUs and link via the extern "C" kernel forward declarations.
#
# Target: NVIDIA T1200 (Turing TU117, sm_75). Requires CUDA 11+ toolkit.

cmake_minimum_required(VERSION 3.20)
project(pathtrace LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_ARCHITECTURES "75")

find_package(CUDAToolkit REQUIRED)
find_package(SDL2 QUIET)  # optional — only needed for the interactive window

set(KERNEL_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../worker-kernels)

# Worker kernel TUs.
set(WORKER_KERNELS
    ${KERNEL_DIR}/raygen.cu
    ${KERNEL_DIR}/intersect.cu
    ${KERNEL_DIR}/shade.cu
    ${KERNEL_DIR}/restir_initial.cu
    ${KERNEL_DIR}/restir_spatial.cu
    ${KERNEL_DIR}/restir_temporal.cu
    ${KERNEL_DIR}/denoiser.cu
)

# Host-side display kernel (separate TU to keep window.cpp host-only).
set(HOST_CUDA_TUS
    src/main.cu
    src/display_kernels.cu
)

set(HOST_CPP_TUS
    # window.cpp is included when SDL2 is found; otherwise the bench paths still work.
)

if(SDL2_FOUND)
    list(APPEND HOST_CPP_TUS src/window.cpp)
endif()

add_executable(pathtrace
    ${HOST_CUDA_TUS}
    ${HOST_CPP_TUS}
    ${WORKER_KERNELS}
)

target_include_directories(pathtrace PRIVATE
    ${KERNEL_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

if(SDL2_FOUND)
    target_link_libraries(pathtrace PRIVATE SDL2::SDL2)
    target_compile_definitions(pathtrace PRIVATE PATHTRACE_HAS_SDL2=1)
endif()

target_link_libraries(pathtrace PRIVATE CUDA::cudart)

set_target_properties(pathtrace PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_ARCHITECTURES "75"
)

# Register-bound + relaxed-constexpr help shade/restir kernels stay within the
# sm_75 register budget. Suppress diagnostic about unused argv in main.
target_compile_options(pathtrace PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
    $<$<COMPILE_LANGUAGE:CUDA>:-maxrregcount=64>
    $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>
)
