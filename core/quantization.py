import math
from dataclasses import dataclass
from typing import Dict, Tuple

import torch


@dataclass
class QuantizationConfig:
    num_bits: int = 8
    group_size: int = 128
    symmetric: bool = False
    eps: float = 1e-8


class BlockwiseQuantizer:
    def __init__(self, config: QuantizationConfig | None = None):
        self.config = config or QuantizationConfig()
        if self.config.num_bits <= 0 or self.config.num_bits > 8:
            raise ValueError("num_bits must be in range [1, 8]")
        if self.config.group_size <= 0:
            raise ValueError("group_size must be positive")

    @property
    def qmax(self) -> int:
        return (1 << self.config.num_bits) - 1

    def _pad_last_dim(self, tensor: torch.Tensor) -> Tuple[torch.Tensor, int]:
        last_dim = tensor.shape[-1]
        remainder = last_dim % self.config.group_size
        if remainder == 0:
            return tensor, 0

        pad = self.config.group_size - remainder
        padded = torch.nn.functional.pad(tensor, (0, pad))
        return padded, pad

    def quantize(self, tensor: torch.Tensor) -> Dict[str, torch.Tensor | Tuple[int, ...] | int]:
        original_shape = tuple(tensor.shape)
        working, pad = self._pad_last_dim(tensor.detach().to(torch.float32))

        flat = working.reshape(-1, self.config.group_size)

        if self.config.symmetric:
            abs_max = flat.abs().amax(dim=1, keepdim=True).clamp_min(self.config.eps)
            scale = abs_max / (self.qmax / 2)
            zero_point = torch.full_like(scale, self.qmax // 2)
            quantized = torch.round(flat / scale + zero_point).clamp(0, self.qmax)
        else:
            min_vals = flat.amin(dim=1, keepdim=True)
            max_vals = flat.amax(dim=1, keepdim=True)
            scale = ((max_vals - min_vals) / self.qmax).clamp_min(self.config.eps)
            zero_point = torch.round(-min_vals / scale).clamp(0, self.qmax)
            quantized = torch.round(flat / scale + zero_point).clamp(0, self.qmax)

        return {
            "quantized": quantized.to(torch.uint8).reshape(*working.shape),
            "scale": scale.reshape(-1),
            "zero_point": zero_point.reshape(-1).to(torch.int32),
            "original_shape": original_shape,
            "pad": pad,
            "group_size": self.config.group_size,
            "num_bits": self.config.num_bits,
        }

    def dequantize(self, packed: Dict[str, torch.Tensor | Tuple[int, ...] | int]) -> torch.Tensor:
        quantized = packed["quantized"].to(torch.float32)
        scale = packed["scale"].reshape(-1, 1)
        zero_point = packed["zero_point"].reshape(-1, 1).to(torch.float32)
        original_shape = packed["original_shape"]
        pad = int(packed["pad"])

        flat = quantized.reshape(-1, self.config.group_size)
        restored = (flat - zero_point) * scale
        restored = restored.reshape(*quantized.shape)

        if pad > 0:
            restored = restored[..., :-pad]

        return restored.reshape(original_shape)

    def estimate_compression_ratio(self, tensor: torch.Tensor) -> float:
        packed = self.quantize(tensor)
        original_bytes = tensor.numel() * tensor.element_size()
        quantized_bytes = packed["quantized"].numel() * packed["quantized"].element_size()
        metadata_bytes = packed["scale"].numel() * packed["scale"].element_size()
        metadata_bytes += packed["zero_point"].numel() * packed["zero_point"].element_size()
        return original_bytes / (quantized_bytes + metadata_bytes)


if __name__ == "__main__":
    tensor = torch.randn(4096, 4096)
    quantizer = BlockwiseQuantizer(QuantizationConfig(num_bits=8, group_size=128))
    packed = quantizer.quantize(tensor)
    restored = quantizer.dequantize(packed)
    rel_error = (torch.norm(tensor - restored) / torch.norm(tensor)).item()
    print(f"relative_error={rel_error:.6f}")
    print(f"compression_ratio={quantizer.estimate_compression_ratio(tensor):.2f}x")
