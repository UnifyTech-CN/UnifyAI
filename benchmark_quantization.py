import time
from dataclasses import asdict

import torch

from core.quantization import BlockwiseQuantizer, QuantizationConfig


def benchmark_quantization(shape=(4096, 4096), runs=10):
    tensor = torch.randn(*shape, dtype=torch.float32)
    quantizer = BlockwiseQuantizer(QuantizationConfig(num_bits=8, group_size=128))

    quant_times = []
    dequant_times = []
    rel_error = None

    for _ in range(runs):
        start = time.perf_counter()
        packed = quantizer.quantize(tensor)
        quant_times.append(time.perf_counter() - start)

        start = time.perf_counter()
        restored = quantizer.dequantize(packed)
        dequant_times.append(time.perf_counter() - start)

        rel_error = (torch.norm(tensor - restored) / torch.norm(tensor)).item()

    return {
        "shape": shape,
        "config": asdict(quantizer.config),
        "avg_quant_ms": sum(quant_times) / runs * 1000,
        "avg_dequant_ms": sum(dequant_times) / runs * 1000,
        "relative_error": rel_error,
        "compression_ratio": quantizer.estimate_compression_ratio(tensor),
    }


if __name__ == "__main__":
    result = benchmark_quantization()
    print("UnifyAI quantization benchmark result:")
    for key, value in result.items():
        print(f"- {key}: {value}")
