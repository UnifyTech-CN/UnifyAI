from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Any

import torch


@dataclass
class PackedTensorHeader:
    name: str
    shape: tuple[int, ...]
    group_size: int
    num_bits: int
    dtype: str


def save_packed_tensor(path: str | Path, header: PackedTensorHeader, payload: Dict[str, Any]) -> None:
    output = {
        "header": {
            "name": header.name,
            "shape": header.shape,
            "group_size": header.group_size,
            "num_bits": header.num_bits,
            "dtype": header.dtype,
        },
        "payload": payload,
    }
    torch.save(output, Path(path))


def load_packed_tensor(path: str | Path) -> Dict[str, Any]:
    return torch.load(Path(path), map_location="cpu")
