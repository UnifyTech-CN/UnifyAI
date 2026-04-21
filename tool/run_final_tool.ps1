param(
  [string]$Mode = 'llama-chat',
  [string]$Prompt = '',
  [string]$SystemPrompt = 'You are a helpful bilingual assistant. Reply naturally in Chinese when the user speaks Chinese.',
  [string]$Model = '',
  [string]$ModelDir = '',
  [string]$Manifest = '',
  [string]$Runtime = 'multi',
  [int]$Limit = 0,
  [int]$Context = 0,
  [int]$GpuLayers = -1,
  [string]$BindHost = '',
  [int]$Port = 0,
  [switch]$Help
)

$ErrorActionPreference = 'Stop'

. (Join-Path $PSScriptRoot 'config.ps1')
$config = Get-CompressionPipelineConfig

function Resolve-StringValue {
  param([string]$Value, [string]$Default)
  if ([string]::IsNullOrWhiteSpace($Value)) { return $Default }
  return $Value
}

function Resolve-IntValue {
  param([int]$Value, [int]$Default)
  if ($Value -le 0) { return $Default }
  return $Value
}

function Show-Usage {
  $projectName = $config.ProjectName
  Write-Host "$projectName final tool usage:"
  Write-Host '  -Mode llama-chat'
  Write-Host '  -Mode llama-once -Prompt "Say hello in Chinese"'
  Write-Host '  -Mode llama-server'
  Write-Host '  -Mode compress-export -ModelDir "C:\GPT\models\Qwen3.5-9B"'
  Write-Host '  -Mode compress-validate -Manifest ".\results\compressed_qwen35_9b\manifest.json"'
  Write-Host '  -Mode compress-runtime -Runtime minimal|multi'
  Write-Host '  -Mode benchmark -ModelDir "C:\GPT\models\Qwen3.5-9B"'
}

if ($Help) {
  Show-Usage
  exit 0
}

$validModes = @('llama-chat', 'llama-once', 'llama-server', 'compress-export', 'compress-validate', 'compress-runtime', 'benchmark')
if ($validModes -notcontains $Mode) {
  throw "unsupported mode: $Mode"
}

if (@('minimal', 'multi') -notcontains $Runtime) {
  throw "unsupported runtime: $Runtime"
}

$workspaceDir = $config.WorkspaceDir
$pythonExe = $config.PythonExe
$llamaDir = $config.LlamaDir
$modelPath = Resolve-StringValue $Model $config.DefaultGGUFModel
$modelDirPath = Resolve-StringValue $ModelDir $config.DefaultQwenSourceModelDir
$manifestPath = Resolve-StringValue $Manifest $config.DefaultCompressedManifest
$contextValue = Resolve-IntValue $Context $config.DefaultContext
$gpuLayersValue = if ($GpuLayers -lt 0) { $config.DefaultGpuLayers } else { $GpuLayers }
$bindHostValue = Resolve-StringValue $BindHost $config.DefaultHost
$portValue = Resolve-IntValue $Port $config.DefaultPort
$systemPromptFileZh = $config.DefaultSystemPromptFileZh

function Invoke-LlamaCli {
  param([bool]$SingleTurn = $false, [bool]$SimpleIo = $false)
  Push-Location $llamaDir
  try {
    $args = @('-m', $modelPath, '-ngl', "$gpuLayersValue", '-c', "$contextValue", '-cnv')
    if ($SimpleIo) {
      $args += @('--simple-io', '-sysf', $systemPromptFileZh)
    } else {
      $args += @('-sys', $SystemPrompt)
    }
    if ($SingleTurn) {
      $args += '-st'
    }
    if (-not [string]::IsNullOrWhiteSpace($Prompt)) {
      $args += @('-p', $Prompt)
    }
    & .\llama-cli.exe @args
  }
  finally {
    Pop-Location
  }
}

function Invoke-LlamaServer {
  Push-Location $llamaDir
  try {
    & .\llama-server.exe -m $modelPath -ngl $gpuLayersValue -c $contextValue --host $bindHostValue --port $portValue
  }
  finally {
    Pop-Location
  }
}

function Invoke-PythonScript {
  param([string]$ScriptPath, [string[]]$ScriptArgs)
  Push-Location $workspaceDir
  try {
    & $pythonExe $ScriptPath @ScriptArgs
  }
  finally {
    Pop-Location
  }
}

switch ($Mode) {
  'llama-chat' {
    Invoke-LlamaCli
  }
  'llama-once' {
    if ([string]::IsNullOrWhiteSpace($Prompt)) {
      $Prompt = 'Say hello in Chinese.'
    }
    Invoke-LlamaCli -SingleTurn $true
  }
  'llama-server' {
    Invoke-LlamaServer
  }
  'compress-export' {
    Invoke-PythonScript -ScriptPath 'convert_qwen35_full_model.py' -ScriptArgs @($modelDirPath)
  }
  'compress-validate' {
    $scriptArgs = @($manifestPath)
    if ($Limit -gt 0) {
      $scriptArgs += @('--limit', "$Limit")
    }
    Invoke-PythonScript -ScriptPath 'validate_qwen35_full_model.py' -ScriptArgs $scriptArgs
  }
  'compress-runtime' {
    if ($Runtime -eq 'minimal') {
      Invoke-PythonScript -ScriptPath 'runtime/minimal_qwen_forward.py' -ScriptArgs @($manifestPath)
    } else {
      Invoke-PythonScript -ScriptPath 'runtime/multi_layer_qwen_forward.py' -ScriptArgs @($manifestPath)
    }
  }
  'benchmark' {
    Invoke-PythonScript -ScriptPath 'run_qwen35_layer_sweep.py' -ScriptArgs @($modelDirPath)
  }
}
