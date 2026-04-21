from __future__ import annotations

import sys
from pathlib import Path


def inspect_path(path: Path) -> None:
    print(f"path={path}")
    print(f"exists={path.exists()}")
    print(f"suffix={path.suffix.lower()}")
    if path.exists() and path.is_file():
        print(f"size_bytes={path.stat().st_size}")

    suffix = path.suffix.lower()
    if suffix == ".gguf":
        print("format=gguf")
        print("next_step=use GGUF reader or llama.cpp tooling to inspect tensor metadata")
        print("note=current compression-pipeline expects raw tensor-like weights, not pre-quantized gguf blocks")
    elif suffix in {".safetensors", ".bin", ".pt", ".pth"}:
        print("format=tensor_container")
        print("next_step=load tensors directly and export a selected layer")
    else:
        print("format=unknown")
        print("next_step=inspect manually")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("usage: python inspect_model_input.py <model-path>")
    inspect_path(Path(sys.argv[1]))
