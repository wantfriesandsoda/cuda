cmake_minimum_required(VERSION 3.20)

project(mnist_mlp LANGUAGES C CXX CUDA)

find_package(CUDAToolkit REQUIRED)

set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_CUDA_ARCHITECTURES 50)
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Wno-deprecated-gpu-targets")

add_executable(mnist_mlp mnist_mlp.cu)

target_compile_features(mnist_mlp PRIVATE cxx_std_17 cuda_std_17)

target_link_libraries(mnist_mlp
    CUDA::cudart
    CUDA::cublas
    m
)
