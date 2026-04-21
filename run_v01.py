from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from benchmark_quantization import benchmark_quantization

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
REPORT = RESULTS / "v0_1_report.json"
BINARY_META = RESULTS / "demo_weight_bin" / "meta.txt"
BUILD_DIR = ROOT / "build-ninja"


def run_command(command: list[str], cwd: Path | None = None) -> str:
    completed = subprocess.run(
        command,
        cwd=str(cwd) if cwd else None,
        text=True,
        capture_output=True,
        check=True,
    )
    return (completed.stdout + completed.stderr).strip()


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)

    quant = benchmark_quantization()

    export_output = run_command([sys.executable, "pack_example.py"], ROOT)

    benchmark_cmd = [
        str(BUILD_DIR / "hip_decode_benchmark_payload.exe"),
        str(BINARY_META),
    ]
    hip_output = run_command(benchmark_cmd, BUILD_DIR)

    report = {
        "project": "UnifyAI-v0.1",
        "project_dir": "UnifyAI",
        "quantization": quant,
        "payload_export": {
            "meta": str(BINARY_META),
            "log": export_output,
        },
        "hip_payload_benchmark": {
            "command": " ".join(benchmark_cmd),
            "log": hip_output,
        },
    }

    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote report to {REPORT}")


if __name__ == "__main__":
    main()
