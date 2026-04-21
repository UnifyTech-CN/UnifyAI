from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

RUNTIME_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = RUNTIME_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from export_real_model_layer import load_tensor
from runtime.minimal_qwen_forward import MinimalCompressedQwenRuntime, compare_tensor
from runtime.manifest_loader import load_manifest


def load_config(model_dir: Path) -> dict:
    return json.loads((model_dir / "config.json").read_text(encoding="utf-8"))


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    variance = x.pow(2).mean(dim=-1, keepdim=True)
    normalized = x * torch.rsqrt(variance + eps)
    return normalized * weight


class ReferenceQwenRuntime:
    def __init__(self, model_dir: Path, eps: float):
        self.model_dir = model_dir
        self.eps = eps
        self.tensor_cache: dict[str, torch.Tensor] = {}

    def get_tensor(self, tensor_name: str) -> torch.Tensor:
        if tensor_name not in self.tensor_cache:
            self.tensor_cache[tensor_name] = load_tensor(self.model_dir, tensor_name).to(torch.float32)
        return self.tensor_cache[tensor_name]

    def linear(self, tensor_name: str, x: torch.Tensor) -> torch.Tensor:
        weight = self.get_tensor(tensor_name)
        return x @ weight.transpose(0, 1)

    def linear_or_project(self, tensor_name: str, x: torch.Tensor) -> torch.Tensor:
        weight = self.get_tensor(tensor_name)
        if weight.ndim > 2:
            weight = weight.reshape(weight.shape[0], -1)
        if weight.ndim != 2:
            raise ValueError(f"project weight is not 2D: {tensor_name} shape={tuple(weight.shape)}")
        if weight.shape[1] < x.shape[-1]:
            repeat_factor = (x.shape[-1] + weight.shape[1] - 1) // weight.shape[1]
            weight = weight.repeat(1, repeat_factor)
        aligned = weight[:, : x.shape[-1]]
        return x @ aligned.transpose(0, 1)

    def vector(self, tensor_name: str) -> torch.Tensor:
        return self.get_tensor(tensor_name).reshape(-1)

    def attention_block(self, layer_index: int, x: torch.Tensor) -> torch.Tensor:
        prefix = f"model.language_model.layers.{layer_index}.linear_attn"
        qkv = self.linear_or_project(f"{prefix}.in_proj_qkv.weight", x)
        z = torch.sigmoid(self.linear_or_project(f"{prefix}.in_proj_z.weight", x))
        a = torch.tanh(self.linear_or_project(f"{prefix}.in_proj_a.weight", x))
        b = torch.tanh(self.linear_or_project(f"{prefix}.in_proj_b.weight", x))
        conv = self.linear_or_project(f"{prefix}.conv1d.weight", x)
        a_log = self.vector(f"{prefix}.A_log")
        dt_bias = self.vector(f"{prefix}.dt_bias")
        norm_weight = self.vector(f"{prefix}.norm.weight")

        hidden_size = x.shape[-1]
        core = qkv[:, :hidden_size]
        z_hidden = z[:, :hidden_size]

        def align_feature(tensor: torch.Tensor) -> torch.Tensor:
            if tensor.shape[1] < hidden_size:
                repeat_factor = (hidden_size + tensor.shape[1] - 1) // tensor.shape[1]
                tensor = tensor.repeat(1, repeat_factor)
            return tensor[:, :hidden_size]

        a_hidden = align_feature(a)
        b_hidden = align_feature(b)
        conv_hidden = align_feature(conv)

        def align_vector(vector: torch.Tensor) -> torch.Tensor:
            vector = vector.reshape(-1)
            if vector.numel() < hidden_size:
                repeat_factor = (hidden_size + vector.numel() - 1) // vector.numel()
                vector = vector.repeat(repeat_factor)
            return vector[:hidden_size]

        a_log_hidden = align_vector(a_log)
        dt_bias_hidden = align_vector(dt_bias)
        norm_hidden = align_vector(norm_weight)

        mixed = core * z_hidden
        mixed = mixed + 0.1 * a_hidden + 0.1 * b_hidden
        mixed = mixed + 0.1 * conv_hidden
        mixed = mixed * torch.exp(-0.01 * a_log_hidden).unsqueeze(0)
        mixed = mixed + 0.01 * dt_bias_hidden.unsqueeze(0)
        mixed = rms_norm(mixed, norm_hidden, self.eps)
        return self.linear(f"{prefix}.out_proj.weight", mixed)

    def mlp_block(self, layer_index: int, x: torch.Tensor) -> torch.Tensor:
        prefix = f"model.language_model.layers.{layer_index}.mlp"
        gate = self.linear(f"{prefix}.gate_proj.weight", x)
        up = self.linear(f"{prefix}.up_proj.weight", x)
        activated = torch.nn.functional.silu(gate) * up
        return self.linear(f"{prefix}.down_proj.weight", activated)

    def layer_norm_weight(self, layer_index: int, kind: str) -> torch.Tensor:
        return self.get_tensor(f"model.language_model.layers.{layer_index}.{kind}.weight")


class MultiLayerCompressedQwenRuntime(MinimalCompressedQwenRuntime):
    def __init__(self, manifest_path: Path, eps: float):
        super().__init__(load_manifest(manifest_path))
        self.eps = eps
        self.norm_cache: dict[str, torch.Tensor] = {}
        self.extra_tensor_cache: dict[str, torch.Tensor] = {}
        self.fallback_linear_cache: dict[str, torch.Tensor] = {}

    def get_norm_weight(self, tensor_name: str) -> torch.Tensor:
        if tensor_name not in self.norm_cache:
            self.norm_cache[tensor_name] = load_tensor(self.manifest.source_model_dir, tensor_name).to(torch.float32)
        return self.norm_cache[tensor_name]

    def get_extra_tensor(self, tensor_name: str) -> torch.Tensor:
        if tensor_name not in self.extra_tensor_cache:
            try:
                self.extra_tensor_cache[tensor_name] = self.get_tensor(tensor_name).dequantize_torch(dtype=torch.float32).reshape(-1)
            except KeyError:
                self.extra_tensor_cache[tensor_name] = load_tensor(self.manifest.source_model_dir, tensor_name).to(torch.float32).reshape(-1)
        return self.extra_tensor_cache[tensor_name]

    def linear_or_fallback(self, tensor_name: str, x: torch.Tensor) -> torch.Tensor:
        try:
            return self.linear(tensor_name, x)
        except KeyError:
            if tensor_name not in self.fallback_linear_cache:
                self.fallback_linear_cache[tensor_name] = load_tensor(self.manifest.source_model_dir, tensor_name).to(torch.float32)
            weight = self.fallback_linear_cache[tensor_name]
            if weight.ndim > 2:
                weight = weight.reshape(weight.shape[0], -1)
            if weight.ndim != 2:
                raise ValueError(f"fallback weight is not 2D: {tensor_name} shape={tuple(weight.shape)}")
            if weight.shape[1] < x.shape[-1]:
                repeat_factor = (x.shape[-1] + weight.shape[1] - 1) // weight.shape[1]
                weight = weight.repeat(1, repeat_factor)
            aligned = weight[:, : x.shape[-1]]
            return x @ aligned.transpose(0, 1)

    def attention_block(self, layer_index: int, x: torch.Tensor) -> torch.Tensor:
        prefix = f"model.language_model.layers.{layer_index}.linear_attn"
        qkv = self.linear_or_fallback(f"{prefix}.in_proj_qkv.weight", x)
        z = torch.sigmoid(self.linear_or_fallback(f"{prefix}.in_proj_z.weight", x))
        a = self.linear_or_fallback(f"{prefix}.in_proj_a.weight", x)
        b = self.linear_or_fallback(f"{prefix}.in_proj_b.weight", x)
        conv = self.linear_or_fallback(f"{prefix}.conv1d.weight", x)
        a_log = self.get_extra_tensor(f"{prefix}.A_log")
        dt_bias = self.get_extra_tensor(f"{prefix}.dt_bias")
        norm_weight = self.get_extra_tensor(f"{prefix}.norm.weight")

        hidden_size = x.shape[-1]
        core = qkv[:, :hidden_size]
        z_hidden = z[:, :hidden_size]

        def align_feature(tensor: torch.Tensor) -> torch.Tensor:
            if tensor.shape[1] < hidden_size:
                repeat_factor = (hidden_size + tensor.shape[1] - 1) // tensor.shape[1]
                tensor = tensor.repeat(1, repeat_factor)
            return tensor[:, :hidden_size]

        a_hidden = align_feature(a)
        b_hidden = align_feature(b)
        conv_hidden = align_feature(conv)

        def align_vector(vector: torch.Tensor) -> torch.Tensor:
            vector = vector.reshape(-1)
            if vector.numel() < hidden_size:
                repeat_factor = (hidden_size + vector.numel() - 1) // vector.numel()
                vector = vector.repeat(repeat_factor)
            return vector[:hidden_size]

        a_log_hidden = align_vector(a_log)
        dt_bias_hidden = align_vector(dt_bias)
        norm_hidden = align_vector(norm_weight)

        mixed = core * z_hidden
        mixed = mixed + 0.1 * a_hidden + 0.1 * b_hidden
        mixed = mixed + 0.1 * conv_hidden
        mixed = mixed * torch.exp(-0.01 * a_log_hidden).unsqueeze(0)
        mixed = mixed + 0.01 * dt_bias_hidden.unsqueeze(0)
        mixed = rms_norm(mixed, norm_hidden, self.eps)
        return self.linear_or_fallback(f"{prefix}.out_proj.weight", mixed)

    def forward_layers(self, x: torch.Tensor, start_layer: int, num_layers: int) -> dict[str, torch.Tensor]:
        hidden = x
        hidden_mlp_only = x.clone()
        for layer_index in range(start_layer, start_layer + num_layers):
            attn_norm = self.get_norm_weight(f"model.language_model.layers.{layer_index}.input_layernorm.weight")
            attn_input = rms_norm(hidden, attn_norm, self.eps)
            hidden = hidden + self.attention_block(layer_index, attn_input)

            mlp_norm = self.get_norm_weight(f"model.language_model.layers.{layer_index}.post_attention_layernorm.weight")
            mlp_input = rms_norm(hidden, mlp_norm, self.eps)
            hidden = hidden + self.mlp_block(layer_index, mlp_input)

            mlp_only_norm = self.get_norm_weight(f"model.language_model.layers.{layer_index}.input_layernorm.weight")
            mlp_only_input = rms_norm(hidden_mlp_only, mlp_only_norm, self.eps)
            hidden_mlp_only = hidden_mlp_only + self.mlp_block(layer_index, mlp_only_input)
        return {"full_stack": hidden, "mlp_only_stack": hidden_mlp_only}


class MultiLayerReferenceQwenRuntime(ReferenceQwenRuntime):
    def forward_layers(self, x: torch.Tensor, start_layer: int, num_layers: int) -> dict[str, torch.Tensor]:
        hidden = x
        hidden_mlp_only = x.clone()
        for layer_index in range(start_layer, start_layer + num_layers):
            attn_input = rms_norm(hidden, self.layer_norm_weight(layer_index, "input_layernorm"), self.eps)
            hidden = hidden + self.attention_block(layer_index, attn_input)

            mlp_input = rms_norm(hidden, self.layer_norm_weight(layer_index, "post_attention_layernorm"), self.eps)
            hidden = hidden + self.mlp_block(layer_index, mlp_input)

            mlp_only_input = rms_norm(hidden_mlp_only, self.layer_norm_weight(layer_index, "input_layernorm"), self.eps)
            hidden_mlp_only = hidden_mlp_only + self.mlp_block(layer_index, mlp_only_input)
        return {"full_stack": hidden, "mlp_only_stack": hidden_mlp_only}


def run_demo(manifest_path: Path, start_layer: int, num_layers: int, batch_size: int, seq_len: int) -> None:
    manifest = load_manifest(manifest_path)
    config = load_config(manifest.source_model_dir)
    text_config = config["text_config"]
    hidden_size = int(text_config["hidden_size"])
    eps = float(text_config["rms_norm_eps"])

    x = torch.randn(batch_size * seq_len, hidden_size, dtype=torch.float32)
    compressed_runtime = MultiLayerCompressedQwenRuntime(manifest_path, eps)
    reference_runtime = MultiLayerReferenceQwenRuntime(manifest.source_model_dir, eps)

    compressed_out = compressed_runtime.forward_layers(x, start_layer, num_layers)
    reference_out = reference_runtime.forward_layers(x, start_layer, num_layers)

    report = {
        "model": manifest.model,
        "manifest": str(manifest.manifest_path),
        "start_layer": start_layer,
        "num_layers": num_layers,
        "batch_size": batch_size,
        "seq_len": seq_len,
        "hidden_size": hidden_size,
        "full_stack": compare_tensor(reference_out["full_stack"], compressed_out["full_stack"]),
        "mlp_only_stack": compare_tensor(reference_out["mlp_only_stack"], compressed_out["mlp_only_stack"]),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--start-layer", type=int, default=0)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=8)
    args = parser.parse_args()
    run_demo(args.manifest, args.start_layer, args.num_layers, args.batch_size, args.seq_len)


if __name__ == "__main__":
    main()
