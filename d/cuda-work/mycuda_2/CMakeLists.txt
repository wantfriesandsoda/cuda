cmake_minimum_required(VERSION 3.24)

project(knn LANGUAGES C CXX CUDA)

find_package(CUDAToolkit REQUIRED)

set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_CUDA_ARCHITECTURES 120)
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Wno-deprecated-gpu-targets")

add_executable(knn knn.cu)

target_compile_features(knn PRIVATE cxx_std_17 cuda_std_17)

target_link_libraries(knn
    CUDA::cudart
)
