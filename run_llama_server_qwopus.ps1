$ErrorActionPreference = 'Stop'

Write-Host 'UnifyAI llama server launcher'

$LlamaDir = 'C:\GPT\llama-b8855-bin-win-hip-radeon-x64'
$Model = 'C:\Users\sonic\.lmstudio\models\Jackrong\Qwopus3.5-9B-v3-GGUF\Qwopus3.5-9B-v3.Q4_K_M.gguf'

Push-Location $LlamaDir
try {
    .\llama-server.exe -m $Model -ngl 99 -c 4096 --host 127.0.0.1 --port 8080
}
finally {
    Pop-Location
}
