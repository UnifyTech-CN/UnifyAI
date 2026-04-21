#ifndef __HIP_PLATFORM_AMD__
#define __HIP_PLATFORM_AMD__
#endif

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <unordered_map>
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

hipError_t launch_decode_int8_weights_float(
    const QuantBlockView& view,
    float* output,
    hipStream_t stream = nullptr);

}  // namespace compression_pipeline

static std::unordered_map<std::string, std::string> read_meta(const std::filesystem::path& meta_path) {
    std::unordered_map<std::string, std::string> values;
    std::ifstream input(meta_path);
    std::string line;
    while (std::getline(input, line)) {
        auto pos = line.find('=');
        if (pos == std::string::npos) {
            continue;
        }
        values[line.substr(0, pos)] = line.substr(pos + 1);
    }
    return values;
}

template <typename T>
static std::vector<T> read_binary(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    auto size = static_cast<std::size_t>(input.tellg());
    input.seekg(0);

    std::vector<T> data(size / sizeof(T));
    input.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(size));
    return data;
}

static std::vector<float> dequantize_reference(
    const std::vector<std::uint8_t>& values,
    const std::vector<float>& scales,
    const std::vector<std::int32_t>& zero_points,
    std::size_t rows,
    std::size_t cols,
    std::size_t group_size) {
    std::vector<float> output(rows * cols, 0.0f);
    for (std::size_t index = 0; index < rows * cols; ++index) {
        std::size_t group_index = index / group_size;
        output[index] = (static_cast<float>(values[index]) - static_cast<float>(zero_points[group_index])) * scales[group_index];
    }
    return output;
}

int main(int argc, char** argv) {
    using namespace compression_pipeline;

    if (argc < 2) {
        std::cerr << "usage: hip_decode_validate_payload <meta.txt>" << std::endl;
        return 1;
    }

    std::filesystem::path meta_path = argv[1];
    auto meta = read_meta(meta_path);
    auto base_dir = meta_path.parent_path();

    std::size_t rows = static_cast<std::size_t>(std::stoull(meta["rows"]));
    std::size_t cols = static_cast<std::size_t>(std::stoull(meta["cols"]));
    std::size_t group_size = static_cast<std::size_t>(std::stoull(meta["group_size"]));
    std::size_t total = rows * cols;

    auto host_values = read_binary<std::uint8_t>(base_dir / meta["quantized_path"]);
    auto host_scales = read_binary<float>(base_dir / meta["scales_path"]);
    auto host_zero_points = read_binary<std::int32_t>(base_dir / meta["zero_points_path"]);
    auto reference = dequantize_reference(host_values, host_scales, host_zero_points, rows, cols, group_size);

    std::uint8_t* device_values = nullptr;
    float* device_scales = nullptr;
    std::int32_t* device_zero_points = nullptr;
    float* device_output = nullptr;

    hipMalloc(&device_values, host_values.size() * sizeof(std::uint8_t));
    hipMalloc(&device_scales, host_scales.size() * sizeof(float));
    hipMalloc(&device_zero_points, host_zero_points.size() * sizeof(std::int32_t));
    hipMalloc(&device_output, total * sizeof(float));

    hipMemcpy(device_values, host_values.data(), host_values.size() * sizeof(std::uint8_t), hipMemcpyHostToDevice);
    hipMemcpy(device_scales, host_scales.data(), host_scales.size() * sizeof(float), hipMemcpyHostToDevice);
    hipMemcpy(device_zero_points, host_zero_points.data(), host_zero_points.size() * sizeof(std::int32_t), hipMemcpyHostToDevice);

    QuantBlockView view {
        device_values,
        device_scales,
        device_zero_points,
        rows,
        cols,
        group_size,
    };

    auto status = launch_decode_int8_weights_float(view, device_output);
    hipDeviceSynchronize();
    if (status != hipSuccess) {
        std::cerr << "launch failed: " << hipGetErrorString(status) << std::endl;
        return 1;
    }

    std::vector<float> host_output(total);
    hipMemcpy(host_output.data(), device_output, total * sizeof(float), hipMemcpyDeviceToHost);

    double sum_sq = 0.0;
    double ref_sq = 0.0;
    double sum_abs = 0.0;
    float max_abs = 0.0f;
    for (std::size_t index = 0; index < total; ++index) {
        float diff = host_output[index] - reference[index];
        float abs_diff = std::abs(diff);
        max_abs = std::max(max_abs, abs_diff);
        sum_abs += abs_diff;
        sum_sq += static_cast<double>(diff) * static_cast<double>(diff);
        ref_sq += static_cast<double>(reference[index]) * static_cast<double>(reference[index]);
    }

    double relative_error = std::sqrt(sum_sq) / std::sqrt(std::max(ref_sq, std::numeric_limits<double>::min()));
    double mean_abs_error = sum_abs / static_cast<double>(total);

    std::cout << "HIP payload decode validation" << std::endl;
    std::cout << "- meta: " << meta_path.string() << std::endl;
    std::cout << "- shape: (" << rows << ", " << cols << ")" << std::endl;
    std::cout << "- group_size: " << group_size << std::endl;
    std::cout << "- relative_error_vs_cpu: " << relative_error << std::endl;
    std::cout << "- max_abs_error_vs_cpu: " << max_abs << std::endl;
    std::cout << "- mean_abs_error_vs_cpu: " << mean_abs_error << std::endl;

    hipFree(device_values);
    hipFree(device_scales);
    hipFree(device_zero_points);
    hipFree(device_output);
    return 0;
}
