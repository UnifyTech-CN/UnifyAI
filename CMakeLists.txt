cmake_minimum_required(VERSION 3.21)

set(HIP_PATH "$ENV{HIP_PATH}" CACHE PATH "Path to HIP SDK root")
if(HIP_PATH)
    list(APPEND CMAKE_PREFIX_PATH "${HIP_PATH}")
    list(APPEND CMAKE_PREFIX_PATH "${HIP_PATH}/lib/cmake")
    list(APPEND CMAKE_PREFIX_PATH "${HIP_PATH}/lib/cmake/hip")
    list(APPEND CMAKE_PREFIX_PATH "${HIP_PATH}/lib/cmake/hip-lang")

    if(NOT DEFINED CMAKE_HIP_COMPILER)
        set(CMAKE_HIP_COMPILER "${HIP_PATH}/bin/clang++.exe" CACHE FILEPATH "HIP compiler" FORCE)
    endif()
endif()

project(compression_pipeline LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(hip-lang REQUIRED CONFIG)

add_executable(hip_decode_benchmark
    host_driver.hip.cpp
    kernels/mixed_precision_decode.hip.cpp
    kernels/memory_pool.hip.cpp
)

add_executable(hip_decode_benchmark_payload
    host_driver_payload.hip.cpp
    kernels/mixed_precision_decode.hip.cpp
    kernels/memory_pool.hip.cpp
)

add_executable(hip_decode_validate_payload
    host_driver_payload_validate.hip.cpp
    kernels/mixed_precision_decode.hip.cpp
    kernels/memory_pool.hip.cpp
)

if(HIP_PATH)
    target_include_directories(hip_decode_benchmark PRIVATE "${HIP_PATH}/include")
    target_include_directories(hip_decode_benchmark_payload PRIVATE "${HIP_PATH}/include")
    target_include_directories(hip_decode_validate_payload PRIVATE "${HIP_PATH}/include")
endif()

target_compile_definitions(hip_decode_benchmark PRIVATE __HIP_PLATFORM_AMD__=1)
target_compile_definitions(hip_decode_benchmark_payload PRIVATE __HIP_PLATFORM_AMD__=1)
target_compile_definitions(hip_decode_validate_payload PRIVATE __HIP_PLATFORM_AMD__=1)
target_compile_options(hip_decode_benchmark PRIVATE -x hip --offload-arch=gfx1151)
target_compile_options(hip_decode_benchmark_payload PRIVATE -x hip --offload-arch=gfx1151)
target_compile_options(hip_decode_validate_payload PRIVATE -x hip --offload-arch=gfx1151)
target_link_options(hip_decode_benchmark PRIVATE --offload-arch=gfx1151)
target_link_options(hip_decode_benchmark_payload PRIVATE --offload-arch=gfx1151)
target_link_options(hip_decode_validate_payload PRIVATE --offload-arch=gfx1151)
target_link_libraries(hip_decode_benchmark PRIVATE hip-lang::device)
target_link_libraries(hip_decode_benchmark_payload PRIVATE hip-lang::device)
target_link_libraries(hip_decode_validate_payload PRIVATE hip-lang::device)
