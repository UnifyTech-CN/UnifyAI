from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open

RUNTIME_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = RUNTIME_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from runtime.compressed_tensor import CompressedTensor
from runtime.manifest_loader import CompressionManifest, load_manifest


def load_config(model_dir: Path) -> dict:
    return json.loads((model_dir / "config.json").read_text(encoding="utf-8"))


def load_original_tensor(model_dir: Path, tensor_name: str) -> torch.Tensor:
    index_data = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    shard_name = index_data["weight_map"][tensor_name]
    shard_path = model_dir / shard_name
    with safe_open(str(shard_path), framework="pt", device="cpu") as handle:
        return handle.get_tensor(tensor_name).to(torch.float32)


class MinimalCompressedQwenRuntime:
    def __init__(self, manifest: CompressionManifest):
        self.manifest = manifest
        self.tensor_cache: dict[str, CompressedTensor] = {}

    def get_tensor(self, tensor_name: str) -> CompressedTensor:
        if tensor_name not in self.tensor_cache:
            entry = self.manifest.by_name(tensor_name)
            self.tensor_cache[tensor_name] = CompressedTensor(entry)
        return self.tensor_cache[tensor_name]

    def linear(self, tensor_name: str, x: torch.Tensor) -> torch.Tensor:
        return self.get_tensor(tensor_name).matmul(x)

    def mlp_block(self, layer_index: int, x: torch.Tensor) -> torch.Tensor:
        prefix = f"model.language_model.layers.{layer_index}.mlp"
        gate = self.linear(f"{prefix}.gate_proj.weight", x)
        up = self.linear(f"{prefix}.up_proj.weight", x)
        activated = torch.nn.functional.silu(gate) * up
        return self.linear(f"{prefix}.down_proj.weight", activated)

    def linear_attention_projections(self, layer_index: int, x: torch.Tensor) -> dict[str, torch.Tensor]:
        prefix = f"model.language_model.layers.{layer_index}.linear_attn"
        return {
            "in_proj_qkv": self.linear(f"{prefix}.in_proj_qkv.weight", x),
            "in_proj_z": self.linear(f"{prefix}.in_proj_z.weight", x),
            "out_proj": self.linear(f"{prefix}.out_proj.weight", x),
        }


def compare_tensor(reference: torch.Tensor, candidate: torch.Tensor) -> dict[str, float]:
    delta = reference - candidate
    return {
        "relative_error": float(torch.norm(delta) / torch.norm(reference)),
        "max_abs_error": float(delta.abs().amax()),
        "mean_abs_error": float(delta.abs().mean()),
    }


def run_demo(manifest_path: Path, layer_index: int, batch_size: int, seq_len: int) -> None:
    manifest = load_manifest(manifest_path)
    config = load_config(manifest.source_model_dir)
    hidden_size = int(config["text_config"]["hidden_size"])

    runtime = MinimalCompressedQwenRuntime(manifest)
    x = torch.randn(batch_size * seq_len, hidden_size, dtype=torch.float32)

    mlp_output = runtime.mlp_block(layer_index, x)
    attn_outputs = runtime.linear_attention_projections(layer_index, x)

    mlp_down_name = f"model.language_model.layers.{layer_index}.mlp.down_proj.weight"
    ref_down = load_original_tensor(manifest.source_model_dir, mlp_down_name)
    ref_gate = load_original_tensor(manifest.source_model_dir, f"model.language_model.layers.{layer_index}.mlp.gate_proj.weight")
    ref_up = load_original_tensor(manifest.source_model_dir, f"model.language_model.layers.{layer_index}.mlp.up_proj.weight")
    ref_mlp = (torch.nn.functional.silu(x @ ref_gate.transpose(0, 1)) * (x @ ref_up.transpose(0, 1))) @ ref_down.transpose(0, 1)

    report = {
        "model": manifest.model,
        "manifest": str(manifest.manifest_path),
        "layer_index": layer_index,
        "batch_size": batch_size,
        "seq_len": seq_len,
        "hidden_size": hidden_size,
        "mlp": compare_tensor(ref_mlp, mlp_output),
        "linear_attention": {},
    }

    for name, compressed_out in attn_outputs.items():
        tensor_name = f"model.language_model.layers.{layer_index}.linear_attn.{name}.weight"
        ref_weight = load_original_tensor(manifest.source_model_dir, tensor_name)
        ref_out = x @ ref_weight.transpose(0, 1)
        report["linear_attention"][name] = compare_tensor(ref_out, compressed_out)

    print(json.dumps(report, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=8)
    args = parser.parse_args()
    run_demo(args.manifest, args.layer, args.batch_size, args.seq_len)


if __name__ == "__main__":
    main()
