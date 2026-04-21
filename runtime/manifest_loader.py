from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class ManifestTensorFiles:
    quantized: Path
    scales: Path
    zero_points: Path
    meta: Path


@dataclass(slots=True)
class ManifestTensorEntry:
    tensor: str
    rows: int
    cols: int
    group_size: int
    num_bits: int
    relative_error: float
    max_abs_error: float
    mean_abs_error: float
    compression_ratio: float
    status: str
    out_dir: Path
    files: ManifestTensorFiles


@dataclass(slots=True)
class CompressionManifest:
    model: str
    source_model_dir: Path
    format: str
    group_size: int
    num_bits: int
    tensor_count: int
    ok_count: int
    error_count: int
    manifest_path: Path
    tensors: list[ManifestTensorEntry]

    def by_name(self, tensor_name: str) -> ManifestTensorEntry:
        for entry in self.tensors:
            if entry.tensor == tensor_name:
                return entry
        raise KeyError(f"tensor not found in manifest: {tensor_name}")


def _resolve_relative(base_dir: Path, raw_path: str) -> Path:
    candidate = Path(raw_path)
    if candidate.is_absolute():
        return candidate
    return (base_dir / candidate).resolve()


def load_manifest(path: str | Path) -> CompressionManifest:
    manifest_path = Path(path).resolve()
    base_dir = manifest_path.parent.parent.parent
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))

    tensors: list[ManifestTensorEntry] = []
    for item in raw["tensors"]:
        if item.get("status") != "ok":
            continue
        files = ManifestTensorFiles(
            quantized=_resolve_relative(base_dir, item["files"]["quantized"]),
            scales=_resolve_relative(base_dir, item["files"]["scales"]),
            zero_points=_resolve_relative(base_dir, item["files"]["zero_points"]),
            meta=_resolve_relative(base_dir, item["files"]["meta"]),
        )
        tensors.append(
            ManifestTensorEntry(
                tensor=item["tensor"],
                rows=int(item["rows"]),
                cols=int(item["cols"]),
                group_size=int(item["group_size"]),
                num_bits=int(item["num_bits"]),
                relative_error=float(item["relative_error"]),
                max_abs_error=float(item["max_abs_error"]),
                mean_abs_error=float(item["mean_abs_error"]),
                compression_ratio=float(item["compression_ratio"]),
                status=str(item["status"]),
                out_dir=_resolve_relative(base_dir, item["out_dir"]),
                files=files,
            )
        )

    return CompressionManifest(
        model=str(raw["model"]),
        source_model_dir=Path(raw["source_model_dir"]),
        format=str(raw["format"]),
        group_size=int(raw["group_size"]),
        num_bits=int(raw["num_bits"]),
        tensor_count=int(raw["tensor_count"]),
        ok_count=int(raw["ok_count"]),
        error_count=int(raw["error_count"]),
        manifest_path=manifest_path,
        tensors=tensors,
    )
