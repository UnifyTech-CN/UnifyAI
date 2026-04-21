from pathlib import Path
from typing import Any

import numpy as np


def _to_numpy(array: Any) -> np.ndarray:
    if hasattr(array, "detach"):
        array = array.detach().cpu().numpy()
    return np.asarray(array)


def export_quantized_binary(out_dir: str | Path, packed: dict[str, Any]) -> dict[str, str]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    quantized = _to_numpy(packed["quantized"]).astype(np.uint8, copy=False)
    scales = _to_numpy(packed["scale"]).astype(np.float32, copy=False)
    zero_points = _to_numpy(packed["zero_point"]).astype(np.int32, copy=False)

    quantized_path = out_dir / "quantized.bin"
    scales_path = out_dir / "scales.bin"
    zero_points_path = out_dir / "zero_points.bin"
    meta_path = out_dir / "meta.txt"

    quantized.tofile(quantized_path)
    scales.tofile(scales_path)
    zero_points.tofile(zero_points_path)

    shape = packed["original_shape"]
    group_size = int(packed["group_size"])
    pad = int(packed["pad"])
    num_bits = int(packed["num_bits"])

    meta_path.write_text(
        "\n".join(
            [
                f"rows={shape[0]}",
                f"cols={shape[1]}",
                f"group_size={group_size}",
                f"pad={pad}",
                f"num_bits={num_bits}",
                f"quantized_path={quantized_path.name}",
                f"scales_path={scales_path.name}",
                f"zero_points_path={zero_points_path.name}",
            ]
        ),
        encoding="utf-8",
    )

    return {
        "quantized": str(quantized_path),
        "scales": str(scales_path),
        "zero_points": str(zero_points_path),
        "meta": str(meta_path),
    }
