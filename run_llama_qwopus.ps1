$ErrorActionPreference = 'Stop'

Write-Host 'UnifyAI llama chat launcher'

$LlamaDir = 'C:\GPT\llama-b8855-bin-win-hip-radeon-x64'
$Model = 'C:\Users\sonic\.lmstudio\models\Jackrong\Qwopus3.5-9B-v3-GGUF\Qwopus3.5-9B-v3.Q4_K_M.gguf'
$Prompt = 'Hello. Give a short self introduction, then say in one sentence what you can help me with.'
$SystemPrompt = 'You are a helpful bilingual assistant. Reply naturally in Chinese when the user speaks Chinese.'

Push-Location $LlamaDir
try {
    .\llama-cli.exe -m $Model -ngl 99 -c 4096 -cnv -sys $SystemPrompt -p $Prompt
}
finally {
    Pop-Location
}
