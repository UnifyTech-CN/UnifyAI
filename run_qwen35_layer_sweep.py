from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import torch

from core.export_binary import export_quantized_binary
from core.export_format import PackedTensorHeader, save_packed_tensor
from core.quantization import BlockwiseQuantizer, QuantizationConfig
from export_real_model_layer import load_tensor


GIT_BASH = Path(r'C:\Program Files\Git\bin\bash.exe')


def build_default_tensors() -> list[str]:
    tensors = ['model.language_model.layers.0.linear_attn.out_proj.weight']
    for layer in range(32):
        tensors.append(f'model.language_model.layers.{layer}.mlp.down_proj.weight')
        tensors.append(f'model.language_model.layers.{layer}.mlp.gate_proj.weight')
    return tensors


def export_tensor(model_dir: Path, tensor_name: str, out_dir: Path, group_size: int = 128, num_bits: int = 8) -> dict[str, object]:
    tensor = load_tensor(model_dir, tensor_name)
    if tensor.ndim != 2:
        raise ValueError(f'expected 2D tensor, got shape={tuple(tensor.shape)}')

    quantizer = BlockwiseQuantizer(QuantizationConfig(num_bits=num_bits, group_size=group_size))
    packed = quantizer.quantize(tensor)

    out_dir.mkdir(parents=True, exist_ok=True)
    header = PackedTensorHeader(
        name=tensor_name,
        shape=tuple(tensor.shape),
        group_size=group_size,
        num_bits=num_bits,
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

    return {
        'tensor': tensor_name,
        'shape': tuple(tensor.shape),
        'relative_error': rel_error,
        'max_abs_error': max_abs_error,
        'mean_abs_error': mean_abs_error,
        'compression_ratio': compression_ratio,
        'meta': exported['meta'],
        'out_dir': str(out_dir),
    }


def parse_meta(meta_path: Path) -> dict[str, str]:
    data: dict[str, str] = {}
    for line in meta_path.read_text(encoding='utf-8').splitlines():
        if '=' in line:
            key, value = line.split('=', 1)
            data[key.strip()] = value.strip()
    return data


def parse_key_value_output(stdout: str) -> dict[str, str]:
    data: dict[str, str] = {}
    for line in stdout.splitlines():
        line = line.strip()
        if line.startswith('- ') and ':' in line:
            key, value = line[2:].split(':', 1)
            data[key.strip()] = value.strip()
    return data


def to_bash_path(path: Path) -> str:
    path_str = str(path.resolve()).replace('\\', '/')
    if len(path_str) >= 2 and path_str[1] == ':':
        return f'/{path_str[0].lower()}{path_str[2:]}'
    return path_str


def run_bash_exe(build_dir: Path, exe_name: str, meta_path: Path) -> dict[str, str]:
    bash_build_dir = to_bash_path(build_dir)
    bash_meta_path = to_bash_path(meta_path)
    command = f'cd {bash_build_dir} && ./{exe_name} {bash_meta_path}'
    result = subprocess.run(
        [str(GIT_BASH), '-lc', command],
        cwd=build_dir,
        capture_output=True,
        text=True,
        check=True,
    )
    return parse_key_value_output(result.stdout)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('model_dir', type=Path)
    parser.add_argument('--out-root', type=Path, default=Path('results/qwen35_sweep_full'))
    parser.add_argument('--tensor', action='append', dest='tensors')
    args = parser.parse_args()

    tensors = args.tensors or build_default_tensors()
    root = Path(__file__).resolve().parent
    build_dir = root / 'build-ninja'

    args.out_root.mkdir(parents=True, exist_ok=True)
    summary: list[dict[str, object]] = []

    for index, tensor_name in enumerate(tensors):
        safe_name = tensor_name.replace('.', '_')
        out_dir = args.out_root / f'{index:03d}_{safe_name}'

        try:
            export_info = export_tensor(args.model_dir, tensor_name, out_dir)
            meta_path = Path(str(export_info['meta']))
            meta_info = parse_meta(meta_path)
            benchmark_info = run_bash_exe(build_dir, 'hip_decode_benchmark_payload.exe', meta_path)
            validate_info = run_bash_exe(build_dir, 'hip_decode_validate_payload.exe', meta_path)

            row = {
                'tensor': tensor_name,
                'rows': int(meta_info['rows']),
                'cols': int(meta_info['cols']),
                'group_size': int(meta_info['group_size']),
                'relative_error': round(float(export_info['relative_error']), 6),
                'max_abs_error': round(float(export_info['max_abs_error']), 6),
                'mean_abs_error': round(float(export_info['mean_abs_error']), 6),
                'compression_ratio': f"{float(export_info['compression_ratio']):.4f}x",
                'elapsed_ms': float(benchmark_info['elapsed_ms']),
                'gpu_relative_error_vs_cpu': float(validate_info['relative_error_vs_cpu']),
                'gpu_max_abs_error_vs_cpu': float(validate_info['max_abs_error_vs_cpu']),
                'gpu_mean_abs_error_vs_cpu': float(validate_info['mean_abs_error_vs_cpu']),
                'out_dir': str(out_dir),
                'status': 'ok',
            }
        except Exception as exc:
            row = {
                'tensor': tensor_name,
                'status': 'error',
                'error_type': type(exc).__name__,
                'error': str(exc),
                'out_dir': str(out_dir),
            }

        summary.append(row)
        print(json.dumps(row, ensure_ascii=False))

    summary_path = args.out_root / 'summary.json'
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'summary={summary_path}')


if __name__ == '__main__':
    main()
