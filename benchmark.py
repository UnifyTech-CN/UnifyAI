import time
from dataclasses import asdict

import torch

from core.low_rank import LowRankConfig, LowRankDecomposition


def benchmark_low_rank(matrix_shape=(2048, 2048), rank_ratio=0.7, runs=5):
    cuda_available = torch.cuda.is_available()
    hip_visible = bool(getattr(torch.version, "hip", None))
    device = "cuda" if cuda_available and not hip_visible else "cpu"
    matrix = torch.randn(*matrix_shape, device=device)

    decomposer = LowRankDecomposition(LowRankConfig(rank_ratio=rank_ratio))

    decompose_times = []
    reconstruct_times = []
    final_error = None

    for _ in range(runs):
        start = time.perf_counter()
        factors = decomposer.decompose(matrix)
        if device == "cuda":
            torch.cuda.synchronize()
        decompose_times.append(time.perf_counter() - start)

        start = time.perf_counter()
        reconstructed = decomposer.reconstruct(factors, "svd")
        if device == "cuda":
            torch.cuda.synchronize()
        reconstruct_times.append(time.perf_counter() - start)

        final_error = (torch.norm(matrix - reconstructed) / torch.norm(matrix)).item()

    return {
        "matrix_shape": matrix_shape,
        "device": device,
        "config": asdict(decomposer.config),
        "compression_ratio": decomposer.get_compression_ratio(matrix),
        "avg_decompose_ms": sum(decompose_times) / runs * 1000,
        "avg_reconstruct_ms": sum(reconstruct_times) / runs * 1000,
        "relative_error": final_error,
    }


if __name__ == "__main__":
    result = benchmark_low_rank()
    print("UnifyAI low-rank benchmark result:")
    for key, value in result.items():
        print(f"- {key}: {value}")
