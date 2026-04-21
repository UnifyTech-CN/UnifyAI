from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open

from core.export_binary import export_quantized_binary
from core.export_format import PackedTensorHeader, save_packed_tensor
from core.quantization import BlockwiseQuantizer, QuantizationConfig


def _resolve_safetensors_path(model_path: Path, tensor_name: str) -> Path:
    if model_path.is_dir():
        index_path = model_path / 'model.safetensors.index.json'
        if index_path.exists():
            data = json.loads(index_path.read_text(encoding='utf-8'))
            weight_map = data.get('weight_map', {})
            shard_name = weight_map.get(tensor_name)
            if shard_name is None:
                raise KeyError(f'tensor not found in index: {tensor_name}')
            shard_path = model_path / shard_name
            if not shard_path.exists():
                raise FileNotFoundError(f'shard file not found: {shard_path}')
            return shard_path

        safetensors_files = sorted(model_path.glob('*.safetensors'))
        if len(safetensors_files) == 1:
            return safetensors_files[0]
        raise ValueError(f'could not resolve safetensors file from directory: {model_path}')

    return model_path


def load_tensor(model_path: Path, tensor_name: str) -> torch.Tensor:
    resolved_path = _resolve_safetensors_path(model_path, tensor_name)

    if resolved_path.suffix == '.safetensors':
        with safe_open(str(resolved_path), framework='pt', device='cpu') as handle:
            return handle.get_tensor(tensor_name).to(torch.float32)

    if resolved_path.suffix in {'.pt', '.pth', '.bin'}:
        data = torch.load(resolved_path, map_location='cpu')
        if tensor_name not in data:
            raise KeyError(f'tensor not found: {tensor_name}')
        return data[tensor_name].to(torch.float32)

    raise ValueError(f'unsupported model format: {resolved_path.suffix}')


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('model_path', type=Path)
    parser.add_argument('tensor_name')
    parser.add_argument('--group-size', type=int, default=128)
    parser.add_argument('--num-bits', type=int, default=8)
    parser.add_argument('--out-dir', type=Path, default=Path('results/real_layer_export'))
    args = parser.parse_args()

    tensor = load_tensor(args.model_path, args.tensor_name)
    if tensor.ndim != 2:
        raise ValueError(f'expected 2D tensor, got shape={tuple(tensor.shape)}')

    quantizer = BlockwiseQuantizer(QuantizationConfig(num_bits=args.num_bits, group_size=args.group_size))
    packed = quantizer.quantize(tensor)

    args.out_dir.mkdir(parents=True, exist_ok=True)

    header = PackedTensorHeader(
        name=args.tensor_name,
        shape=tuple(tensor.shape),
        group_size=args.group_size,
        num_bits=args.num_bits,
        dtype=str(tensor.dtype),
    )

    save_packed_tensor(args.out_dir / 'layer.pt', header, packed)
    exported = export_quantized_binary(args.out_dir, packed)

    restored = quantizer.dequantize(packed)
    rel_error = (torch.norm(tensor - restored) / torch.norm(tensor)).item()
    compression_ratio = quantizer.estimate_compression_ratio(tensor)

    print(f'tensor={args.tensor_name}')
    print(f'shape={tuple(tensor.shape)}')
    print(f'relative_error={rel_error:.6f}')
    print(f'compression_ratio={compression_ratio:.4f}x')
    for key, value in exported.items():
        print(f'{key}={value}')


if __name__ == '__main__':
    main()
