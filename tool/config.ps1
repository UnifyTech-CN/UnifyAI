$ErrorActionPreference = 'Stop'

$Script:UnifyAIConfig = @{
    ProjectName = 'UnifyAI'
    ProjectDirName = 'UnifyAI'
    WorkspaceDir = 'C:\Users\sonic\.openclaw\workspace\UnifyAI'
    PythonExe = 'python'
    LlamaDir = 'C:\GPT\llama-b8855-bin-win-hip-radeon-x64'
    DefaultGGUFModel = 'C:\Users\sonic\.lmstudio\models\Jackrong\Qwopus3.5-9B-v3-GGUF\Qwopus3.5-9B-v3.Q4_K_M.gguf'
    DefaultQwenSourceModelDir = 'C:\GPT\models\Qwen3.5-9B'
    DefaultCompressedManifest = 'C:\Users\sonic\.openclaw\workspace\UnifyAI\results\compressed_qwen35_9b\manifest.json'
    DefaultSystemPromptFileZh = 'C:\Users\sonic\.openclaw\workspace\UnifyAI\prompts\system_zh.txt'
    DefaultContext = 4096
    DefaultGpuLayers = 99
    DefaultHost = '127.0.0.1'
    DefaultPort = 8080
}

function Get-CompressionPipelineConfig {
    return $Script:UnifyAIConfig
}
