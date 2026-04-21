$ErrorActionPreference = 'Stop'

Write-Host 'UnifyAI v0.1 pipeline runner'

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$GitBash = 'C:\Program Files\Git\bin\bash.exe'
$Rocm = '/c/Program Files/AMD/ROCm/7.1'

Push-Location $Root
try {
    python pack_example.py

    & $GitBash -lc "cd /c/Users/sonic/.openclaw/workspace/UnifyAI && cmake -S . -B build-ninja -G Ninja -DHIP_PATH='$Rocm' -DCMAKE_CXX_COMPILER='$Rocm/bin/clang++.exe' -DCMAKE_BUILD_TYPE=Release && cmake --build build-ninja -j1 --target hip_decode_benchmark_payload"

    & $GitBash -lc "cd /c/Users/sonic/.openclaw/workspace/UnifyAI/build-ninja && ./hip_decode_benchmark_payload.exe ../results/demo_weight_bin/meta.txt"

    python run_v01.py
}
finally {
    Pop-Location
}
