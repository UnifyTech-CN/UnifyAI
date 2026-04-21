#ifndef __HIP_PLATFORM_AMD__
#define __HIP_PLATFORM_AMD__
#endif

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <chrono>
#include <cstdint>
#include <iostream>
#include <random>
#include <vector>

namespace compression_pipeline {

struct QuantBlockView {
    const std::uint8_t* values;
    const float* scales;
    const std::int32_t* zero_points;
    std::size_t rows;
    std::size_t cols;
    std::size_t group_size;
};

hipError_t launch_decode_int8_weights(
    const QuantBlockView& view,
    __half* output,
    hipStream_t stream = nullptr);

}  // namespace compression_pipeline

int main() {
    using namespace compression_pipeline;

    constexpr std::size_t rows = 4096;
    constexpr std::size_t cols = 4096;
    constexpr std::size_t group_size = 128;
    constexpr std::size_t total = rows * cols;
    constexpr std::size_t groups = total / group_size;

    std::vector<std::uint8_t> host_values(total);
    std::vector<float> host_scales(groups, 0.02f);
    std::vector<std::int32_t> host_zero_points(groups, 127);

    std::mt19937 rng(42);
    std::uniform_int_distribution<int> dist(0, 255);
    for (auto& value : host_values) {
        value = static_cast<std::uint8_t>(dist(rng));
    }

    std::uint8_t* device_values = nullptr;
    float* device_scales = nullptr;
    std::int32_t* device_zero_points = nullptr;
    __half* device_output = nullptr;

    hipMalloc(&device_values, total * sizeof(std::uint8_t));
    hipMalloc(&device_scales, groups * sizeof(float));
    hipMalloc(&device_zero_points, groups * sizeof(std::int32_t));
    hipMalloc(&device_output, total * sizeof(__half));

    hipMemcpy(device_values, host_values.data(), total * sizeof(std::uint8_t), hipMemcpyHostToDevice);
    hipMemcpy(device_scales, host_scales.data(), groups * sizeof(float), hipMemcpyHostToDevice);
    hipMemcpy(device_zero_points, host_zero_points.data(), groups * sizeof(std::int32_t), hipMemcpyHostToDevice);

    QuantBlockView view {
        device_values,
        device_scales,
        device_zero_points,
        rows,
        cols,
        group_size,
    };

    hipDeviceSynchronize();
    auto start = std::chrono::high_resolution_clock::now();
    hipError_t status = launch_decode_int8_weights(view, device_output);
    hipDeviceSynchronize();
    auto end = std::chrono::high_resolution_clock::now();

    if (status != hipSuccess) {
        std::cerr << "launch failed: " << hipGetErrorString(status) << std::endl;
        return 1;
    }

    double elapsed_ms = std::chrono::duration<double, std::milli>(end - start).count();
    std::cout << "HIP decode benchmark" << std::endl;
    std::cout << "- shape: (" << rows << ", " << cols << ")" << std::endl;
    std::cout << "- group_size: " << group_size << std::endl;
    std::cout << "- elapsed_ms: " << elapsed_ms << std::endl;

    hipFree(device_values);
    hipFree(device_scales);
    hipFree(device_zero_points);
    hipFree(device_output);
    return 0;
}
