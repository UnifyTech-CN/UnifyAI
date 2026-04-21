# UnifyAI Final Tool Wrapper

这套 `tool/` 目录是 `UnifyAI` 的第一版最终交付封装。

它先解决“能不能直接用”的问题：把现有两条已经可工作的路线收口到同一个入口，而不是一开始就去改 `llama.cpp` 内核。

- `llama.cpp` + `GGUF`：负责真实可用的聊天、单次推理、服务启动
- `UnifyAI` 压缩链路：负责压缩导出、GPU/CPU 一致性验证、runtime 实验

## 命名说明

- 项目展示名统一为 `UnifyAI`
- 当前交付目录已经是 `UnifyAI`
- 旧目录 `compression-pipeline` 暂时保留，作为迁移期备份

## 当前交付内容

- `tool/config.ps1`：统一默认路径、模型位置、上下文长度、GPU layers、服务地址
- `tool/run_final_tool.ps1`：统一入口脚本
- `tool/run_final_server.ps1`：快速启动 server 的薄封装
- `tool/README_TOOL.md`：交付说明

## 已验证状态

目前已经确认的事实：

- `run_final_tool.ps1 -Help` 可以正常输出帮助
- `run_final_tool.ps1 -Mode llama-once -Prompt "Say hello in Chinese"` 已在本机真实跑通
- 本机 `llama.cpp` 走的是 AMD HIP / ROCm 路线
- 当前基线模型是 `Qwopus3.5-9B-v3.Q4_K_M.gguf`
- 压缩产物验证链路已有现成成功结果：`results/compressed_qwen35_9b/validation_summary.json` 中 `202/202` tensor 为 `ok`

### 最近一次 `llama-once` 真实输出

命令：

```powershell
powershell -ExecutionPolicy Bypass -File .\tool\run_final_tool.ps1 -Mode llama-once -Prompt "Say hello in Chinese"
```

模型输出：

```text
你好！有什么我可以帮你的吗？
```

运行日志中同时确认了：

- 成功加载模型 `Qwopus3.5-9B-v3.Q4_K_M.gguf`
- 成功加载 `ggml-hip.dll`
- 识别到 AMD 设备 `AMD Radeon(TM) 8060S Graphics`

## 当前支持模式

- `llama-chat`：启动 `llama-cli.exe` 聊天模式
- `llama-once`：执行一次单轮 prompt
- `llama-server`：启动 `llama-server.exe`
- `compress-export`：导出完整 Qwen3.5-9B 压缩结果
- `compress-validate`：验证压缩产物的 GPU/CPU 一致性
- `compress-runtime`：运行最小 runtime 或多层 runtime
- `benchmark`：运行 `run_qwen35_layer_sweep.py`

## 快速用法

### 启动聊天

```powershell
.\tool\run_final_tool.ps1 -Mode llama-chat
```

### 单次提问

```powershell
.\tool\run_final_tool.ps1 -Mode llama-once -Prompt "用中文介绍一下你自己"
```

### 启动服务

```powershell
.\tool\run_final_tool.ps1 -Mode llama-server
```

或者：

```powershell
.\tool\run_final_server.ps1
```

### 导出压缩模型

```powershell
.\tool\run_final_tool.ps1 -Mode compress-export -ModelDir "C:\GPT\models\Qwen3.5-9B"
```

### 验证压缩结果

```powershell
.\tool\run_final_tool.ps1 -Mode compress-validate -Manifest ".\results\compressed_qwen35_9b\manifest.json"
```

### 运行 runtime

```powershell
.\tool\run_final_tool.ps1 -Mode compress-runtime -Runtime minimal
```

```powershell
.\tool\run_final_tool.ps1 -Mode compress-runtime -Runtime multi
```

### 运行 sweep benchmark

```powershell
.\tool\run_final_tool.ps1 -Mode benchmark -ModelDir "C:\GPT\models\Qwen3.5-9B"
```

## 建议使用顺序

如果你是第一次接手这个项目，建议按这个顺序验证：

1. 先跑帮助输出，确认脚本入口没坏
2. 再跑 `llama-once`，确认本机推理可用
3. 再跑 `llama-server`，确认服务模式可用
4. 最后再跑 `compress-validate` / `compress-runtime`，确认压缩链路

## 设计原则

第一阶段目标：

1. 统一入口
2. 收口路径配置
3. 复用现有脚本和 Python 能力
4. 先交付可用工具壳
5. 保持对现有仓库最小侵入

第二阶段再考虑：

1. `UnifyAI` 自定义格式直接接入 `llama.cpp`
2. 自定义 loader / quant type / HIP backend 集成
3. 端到端生成式推理链路整合
4. 用压缩权重替换掉当前 `GGUF` 基线路径

## 默认配置

默认路径在 `tool/config.ps1` 中配置，包括：

- `WorkspaceDir`
- `PythonExe`
- `LlamaDir`
- `DefaultGGUFModel`
- `DefaultQwenSourceModelDir`
- `DefaultCompressedManifest`
- `DefaultSystemPromptFileZh`
- `DefaultContext`
- `DefaultGpuLayers`
- `DefaultHost`
- `DefaultPort`

启动 server 时如需自定义监听地址，使用 `-BindHost`，不要用 `-Host`，因为 `Host` 是 PowerShell 保留变量名。

如果你换模型、换目录、换机器，优先改 `tool/config.ps1`。

## 当前边界

这一版已经能当“统一启动器”使用，但它还不是“压缩权重直接生成式推理”的最终形态。

当前仍然是两条路线并存：

- 可直接交付使用的，是 `GGUF + llama.cpp`
- 自定义压缩格式目前已完成导出、验证、runtime 实验，但还没直接接进 `llama.cpp` 生成链路

这不是缺陷，而是当前阶段的工程选择：先把能稳定交付的部分封好，再继续推进真正的格式集成。
