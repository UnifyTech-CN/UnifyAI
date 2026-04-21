from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from core.export_binary import export_quantized_binary
from core.export_format import PackedTensorHeader, save_packed_tensor
from core.quantization import BlockwiseQuantizer, QuantizationConfig
from export_real_model_layer import load_tensor


def select_tensors(index_data: dict) -> list[str]:
    weight_map = index_data.get('weight_map', {})
    selected: list[str] = []
    suffixes = (
        '.mlp.down_proj.weight',
        '.mlp.gate_proj.weight',
        '.mlp.up_proj.weight',
        '.linear_attn.out_proj.weight',
        '.linear_attn.in_proj_qkv.weight',
        '.linear_attn.in_proj_z.weight',
        '.linear_attn.in_proj_a.weight',
        '.linear_attn.in_proj_b.weight',
        '.linear_attn.conv1d.weight',
        '.linear_attn.norm.weight',
        '.linear_attn.A_log',
        '.linear_attn.dt_bias',
        '.self_attn.q_proj.weight',
        '.self_attn.k_proj.weight',
        '.self_attn.v_proj.weight',
        '.self_attn.o_proj.weight',
        '.self_attn.q_norm.weight',
        '.self_attn.k_norm.weight',
        'model.language_model.embed_tokens.weight',
        'lm_head.weight',
    )
    for tensor_name in sorted(weight_map):
        if not tensor_name.startswith('model.language_model.') and tensor_name != 'lm_head.weight':
            continue
        if tensor_name.endswith(suffixes) or tensor_name in {'model.language_model.embed_tokens.weight', 'lm_head.weight'}:
            selected.append(tensor_name)
    return selected


def export_tensor(model_dir: Path, tensor_name: str, out_dir: Path, quantizer: BlockwiseQuantizer) -> dict[str, object]:
    tensor = load_tensor(model_dir, tensor_name)
    original_shape = tuple(tensor.shape)
    flattened = False
    if tensor.ndim == 1:
        tensor = tensor.unsqueeze(0)
        flattened = True
    elif tensor.ndim != 2:
        raise ValueError(f'expected 1D or 2D tensor, got shape={tuple(tensor.shape)}')

    packed = quantizer.quantize(tensor)
    out_dir.mkdir(parents=True, exist_ok=True)

    header = PackedTensorHeader(
        name=tensor_name,
        shape=tuple(tensor.shape),
        group_size=int(packed['group_size']),
        num_bits=int(packed['num_bits']),
        dtype=str(tensor.dtype),
    )
    save_packed_tensor(out_dir / 'layer.pt', header, packed)
    exported = export_quantized_binary(out_dir, packed)

    restored = quantizer.dequantize(packed)
    delta = tensor - restored
    rel_error = (torch.norm(delta) / torch.norm(tensor)).item()
    max_abs_error = delta.abs().amax().item()
    mean_abs_error = delta.abs().mean().item()
    compression_ratio = quantizer.estimate_compression_ratio(tensor)

    row = {
        'tensor': tensor_name,
        'rows': int(tensor.shape[0]),
        'cols': int(tensor.shape[1]),
        'group_size': int(packed['group_size']),
        'num_bits': int(packed['num_bits']),
        'relative_error': rel_error,
        'max_abs_error': max_abs_error,
        'mean_abs_error': mean_abs_error,
        'compression_ratio': compression_ratio,
        'files': exported,
        'out_dir': str(out_dir),
        'original_shape': list(original_shape),
    }
    if flattened:
        row['flattened_from_1d'] = True
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('model_dir', type=Path)
    parser.add_argument('--out-dir', type=Path, default=Path('results/compressed_qwen35_9b'))
    parser.add_argument('--group-size', type=int, default=128)
    parser.add_argument('--num-bits', type=int, default=8)
    args = parser.parse_args()

    index_path = args.model_dir / 'model.safetensors.index.json'
    index_data = json.loads(index_path.read_text(encoding='utf-8'))
    tensors = select_tensors(index_data)

    quantizer = BlockwiseQuantizer(QuantizationConfig(num_bits=args.num_bits, group_size=args.group_size))
    args.out_dir.mkdir(parents=True, exist_ok=True)

    entries: list[dict[str, object]] = []
    for index, tensor_name in enumerate(tensors):
        safe_name = tensor_name.replace('.', '_')
        tensor_out_dir = args.out_dir / f'{index:04d}_{safe_name}'
        try:
            row = export_tensor(args.model_dir, tensor_name, tensor_out_dir, quantizer)
            row['status'] = 'ok'
        except Exception as exc:
            row = {
                'tensor': tensor_name,
                'status': 'error',
                'error_type': type(exc).__name__,
                'error': str(exc),
                'out_dir': str(tensor_out_dir),
            }
        entries.append(row)
        print(json.dumps(row, ensure_ascii=False))

    ok_entries = [entry for entry in entries if entry.get('status') == 'ok']
    manifest = {
        'model': 'Qwen3.5-9B',
        'source_model_dir': str(args.model_dir),
        'format': 'compression-pipeline.v0.2',
        'group_size': args.group_size,
        'num_bits': args.num_bits,
        'tensor_count': len(entries),
        'ok_count': len(ok_entries),
        'error_count': len(entries) - len(ok_entries),
        'tensors': entries,
    }

    manifest_path = args.out_dir / 'manifest.json'
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'manifest={manifest_path}')


if __name__ == '__main__':
    main()
