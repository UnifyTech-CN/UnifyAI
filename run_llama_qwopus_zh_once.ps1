$ErrorActionPreference = 'Stop'

$LlamaDir = 'C:\GPT\llama-b8855-bin-win-hip-radeon-x64'
$Model = 'C:\Users\sonic\.lmstudio\models\Jackrong\Qwopus3.5-9B-v3-GGUF\Qwopus3.5-9B-v3.Q4_K_M.gguf'
$SystemPromptFile = 'C:\Users\sonic\.openclaw\workspace\compression-pipeline\prompts\system_zh.txt'
$PromptFile = 'C:\Users\sonic\.openclaw\workspace\compression-pipeline\prompts\intro_zh.txt'

Push-Location $LlamaDir
try {
    .\llama-cli.exe -m $Model -ngl 99 -c 4096 -cnv -st --simple-io -sysf $SystemPromptFile -f $PromptFile
}
finally {
    Pop-Location
}
