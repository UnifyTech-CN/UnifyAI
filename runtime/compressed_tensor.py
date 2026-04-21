from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .manifest_loader import ManifestTensorEntry


@dataclass(slots=True)
class TensorMeta:
    rows: int
    cols: int
    group_size: int
    pad: int
    num_bits: int


class CompressedTensor:
    def __init__(self, entry: ManifestTensorEntry):
        self.entry = entry
        self.meta = self._read_meta(entry.files.meta)
        self.quantized = np.fromfile(entry.files.quantized, dtype=np.uint8)
        self.scales = np.fromfile(entry.files.scales, dtype=np.float32)
        self.zero_points = np.fromfile(entry.files.zero_points, dtype=np.int32)

        padded_cols = self.meta.cols + self.meta.pad
        if padded_cols % self.meta.group_size != 0:
            raise ValueError(f"invalid padded_cols/group_size for {entry.tensor}")
        self.groups_per_row = padded_cols // self.meta.group_size
        self.expected_quantized = self.meta.rows * padded_cols
        self.expected_groups = self.meta.rows * self.groups_per_row

        if self.quantized.size != self.expected_quantized:
            raise ValueError(
                f"quantized size mismatch for {entry.tensor}: {self.quantized.size} != {self.expected_quantized}"
            )
        if self.scales.size != self.expected_groups:
            raise ValueError(
                f"scales size mismatch for {entry.tensor}: {self.scales.size} != {self.expected_groups}"
            )
        if self.zero_points.size != self.expected_groups:
            raise ValueError(
                f"zero_points size mismatch for {entry.tensor}: {self.zero_points.size} != {self.expected_groups}"
            )

    @staticmethod
    def _read_meta(path: Path) -> TensorMeta:
        raw: dict[str, str] = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip() or "=" not in line:
                continue
            key, value = line.split("=", 1)
            raw[key.strip()] = value.strip()
        return TensorMeta(
            rows=int(raw["rows"]),
            cols=int(raw["cols"]),
            group_size=int(raw["group_size"]),
            pad=int(raw["pad"]),
            num_bits=int(raw["num_bits"]),
        )

    def dequantize_numpy(self) -> np.ndarray:
        padded_cols = self.meta.cols + self.meta.pad
        quantized = self.quantized.reshape(self.meta.rows, padded_cols).astype(np.float32)
        scales = self.scales.reshape(self.meta.rows, self.groups_per_row)
        zero_points = self.zero_points.reshape(self.meta.rows, self.groups_per_row).astype(np.float32)

        restored = np.empty((self.meta.rows, padded_cols), dtype=np.float32)
        for group_index in range(self.groups_per_row):
            start = group_index * self.meta.group_size
            end = start + self.meta.group_size
            restored[:, start:end] = (quantized[:, start:end] - zero_points[:, group_index:group_index + 1]) * scales[:, group_index:group_index + 1]
        if self.meta.pad:
            restored = restored[:, : self.meta.cols]
        return restored

    def dequantize_torch(self, device: str | torch.device = "cpu", dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return torch.from_numpy(self.dequantize_numpy()).to(device=device, dtype=dtype)

    def matmul(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.dequantize_torch(device=x.device, dtype=x.dtype)
        return x @ weight.transpose(0, 1)
