from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path


GIT_BASH = Path(r'C:\Program Files\Git\bin\bash.exe')


def to_bash_path(path: Path) -> str:
    path_str = str(path.resolve()).replace('\\', '/')
    if len(path_str) >= 2 and path_str[1] == ':':
        return f'/{path_str[0].lower()}{path_str[2:]}'
    return path_str


def parse_key_value_output(stdout: str) -> dict[str, str]:
    data: dict[str, str] = {}
    for line in stdout.splitlines():
        line = line.strip()
        if line.startswith('- ') and ':' in line:
            key, value = line[2:].split(':', 1)
            data[key.strip()] = value.strip()
    return data


def run_bash_exe(build_dir: Path, exe_name: str, meta_path: Path) -> dict[str, str]:
    command = f'cd {to_bash_path(build_dir)} && ./{exe_name} {to_bash_path(meta_path)}'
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
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--limit', type=int, default=0)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
    build_dir = Path(__file__).resolve().parent / 'build-ninja'

    rows: list[dict[str, object]] = []
    ok_entries = [entry for entry in manifest['tensors'] if entry.get('status') == 'ok']
    if args.limit > 0:
        ok_entries = ok_entries[: args.limit]

    for entry in ok_entries:
        meta_path = Path(entry['files']['meta'])
        try:
            benchmark = run_bash_exe(build_dir, 'hip_decode_benchmark_payload.exe', meta_path)
            validate = run_bash_exe(build_dir, 'hip_decode_validate_payload.exe', meta_path)
            row = {
                'tensor': entry['tensor'],
                'elapsed_ms': float(benchmark['elapsed_ms']),
                'gpu_relative_error_vs_cpu': float(validate['relative_error_vs_cpu']),
                'gpu_max_abs_error_vs_cpu': float(validate['max_abs_error_vs_cpu']),
                'gpu_mean_abs_error_vs_cpu': float(validate['mean_abs_error_vs_cpu']),
                'status': 'ok',
            }
        except Exception as exc:
            row = {
                'tensor': entry['tensor'],
                'status': 'error',
                'error_type': type(exc).__name__,
                'error': str(exc),
            }
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False))

    summary_path = args.manifest.parent / 'validation_summary.json'
    summary_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'summary={summary_path}')


if __name__ == '__main__':
    main()
