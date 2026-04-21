$ErrorActionPreference = 'Stop'

$ScriptPath = Join-Path $PSScriptRoot 'run_final_tool.ps1'
& $ScriptPath -Mode llama-server @args
