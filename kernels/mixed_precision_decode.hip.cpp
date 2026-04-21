#ifndef __HIP_PLATFORM_AMD__
#define __HIP_PLATFORM_AMD__
#endif

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <cstddef>
#include <cstdint>

namespace compression_pipeline {

struct QuantBlockView {
    const std::uint8_t* values;
    const float* scales;
    const std::int32_t* zero_points;
    std::size_t rows;
    std::size_t cols;
    std::size_t group_size;
};

__global__ void decode_int8_weights_kernel_half(
    const std::uint8_t* quantized,
    const float* scales,
    const std::int32_t* zero_points,
    __half* output,
    std::size_t rows,
    std::size_t cols,
    std::size_t group_size) {
    std::size_t linear_index = blockIdx.x * blockDim.x + threadIdx.x;
    std::size_t total = rows * cols;

    if (linear_index >= total) {
        return;
    }

    std::size_t group_index = linear_index / group_size;
    float scale = scales[group_index];
    float zero = static_cast<float>(zero_points[group_index]);
    float value = (static_cast<float>(quantized[linear_index]) - zero) * scale;
    output[linear_index] = __float2half(value);
}

__global__ void decode_int8_weights_kernel_float(
    const std::uint8_t* quantized,
    const float* scales,
    const std::int32_t* zero_points,
    float* output,
    std::size_t rows,
    std::size_t cols,
    std::size_t group_size) {
    std::size_t linear_index = blockIdx.x * blockDim.x + threadIdx.x;
    std::size_t total = rows * cols;

    if (linear_index >= total) {
        return;
    }

    std::size_t group_index = linear_index / group_size;
    float scale = scales[group_index];
    float zero = static_cast<float>(zero_points[group_index]);
    output[linear_index] = (static_cast<float>(quantized[linear_index]) - zero) * scale;
}

hipError_t launch_decode_int8_weights(
    const QuantBlockView& view,
    __half* output,
    hipStream_t stream = nullptr) {
    if (view.rows == 0 || view.cols == 0 || view.group_size == 0) {
        return hipErrorInvalidValue;
    }

    std::size_t total = view.rows * view.cols;
    constexpr int threads_per_block = 256;
    int blocks = static_cast<int>((total + threads_per_block - 1) / threads_per_block);

    hipLaunchKernelGGL(
        decode_int8_weights_kernel_half,
        dim3(blocks),
        dim3(threads_per_block),
        0,
        stream,
        view.values,
        view.scales,
        view.zero_points,
        output,
        view.rows,
        view.cols,
        view.group_size);

    return hipGetLastError();
}

hipError_t launch_decode_int8_weights_float(
    const QuantBlockView& view,
    float* output,
    hipStream_t stream = nullptr) {
    if (view.rows == 0 || view.cols == 0 || view.group_size == 0) {
        return hipErrorInvalidValue;
    }

    std::size_t total = view.rows * view.cols;
    constexpr int threads_per_block = 256;
    int blocks = static_cast<int>((total + threads_per_block - 1) / threads_per_block);

    hipLaunchKernelGGL(
        decode_int8_weights_kernel_float,
        dim3(blocks),
        dim3(threads_per_block),
        0,
        stream,
        view.values,
        view.scales,
        view.zero_points,
        output,
        view.rows,
        view.cols,
        view.group_size);

    return hipGetLastError();
}

}  // namespace compression_pipeline
