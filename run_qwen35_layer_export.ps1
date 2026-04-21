param(
    [Parameter(Mandatory = $true)]
    [string]$ModelPath,

    [string]$TensorName = 'model.layers.0.mlp.down_proj.weight',

    [string]$OutDir = 'C:\Users\sonic\.openclaw\workspace\UnifyAI\results\qwen35_real_layer'
)

Write-Host 'UnifyAI real-layer export'

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path

Push-Location $Root
try {
    python .\export_real_model_layer.py $ModelPath $TensorName --out-dir $OutDir

    & 'C:\Program Files\Git\bin\bash.exe' -lc "cd /c/Users/sonic/.openclaw/workspace/UnifyAI/build-ninja && ./hip_decode_benchmark_payload.exe ../results/qwen35_real_layer/meta.txt"
}
finally {
    Pop-Location
}
