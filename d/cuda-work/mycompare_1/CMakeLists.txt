cmake_minimum_required(VERSION 3.28)

project(mycompare_1 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CUDA_STANDARD 20)

add_executable(mycompare_1 main.cu)

# Automatically compile for the installed GPU.
# For a specific architecture replace "native" with e.g. 120.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set_property(TARGET mycompare_1 PROPERTY CUDA_ARCHITECTURES native)
endif()

if(MSVC)
    target_compile_options(mycompare_1 PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:/O2>
        $<$<COMPILE_LANGUAGE:CUDA>:-O3;-lineinfo>
    )
else()
    target_compile_options(mycompare_1 PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-O3>
        $<$<COMPILE_LANGUAGE:CUDA>:-O3;-lineinfo>
    )
endif()