cmake_minimum_required(VERSION 3.22)

project(cuda_operator_practice LANGUAGES CXX CUDA)

find_package(CUDAToolkit REQUIRED)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)


if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Common CUDA architecture default. Override with -DCMAKE_CUDA_ARCHITECTURES=xx
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 89)
endif()

include_directories(include)
include_directories("/usr/local/cuda/include")

# Enable debuggable host/device code in Debug builds.
add_compile_options(
  "$<$<AND:$<CONFIG:Debug>,$<COMPILE_LANGUAGE:CXX>>:-O0;-g3>"
  "$<$<AND:$<CONFIG:Debug>,$<COMPILE_LANGUAGE:CUDA>>:-O0;-g;-G>"
)

file(GLOB_RECURSE SRC_FILES CONFIGURE_DEPENDS
    "src/ops/*.cu"
)

add_executable(vec_add
    src/vec_add.cpp
    ${SRC_FILES}
)

add_executable(sgemm
    src/sgemm.cpp
    ${SRC_FILES}
)

add_executable(reduce
    src/reduce.cpp
    ${SRC_FILES}
)

add_executable(dotprod
    src/dotprod.cpp
    ${SRC_FILES}
)

add_executable(scan
    src/scan.cpp
    ${SRC_FILES}
)

add_executable(mat_transpose
    src/mat_transpose.cpp
    ${SRC_FILES}
)
