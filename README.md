# UnifyAI v0.1

`UnifyAI` 是当前项目的新名称。

一个可运行的最小交付版本，目标是验证这条路线：

- Python 侧做 block-wise 量化压缩
- 导出真实 payload（二进制 + metadata）
- Windows 上用 AMD ROCm / HIP kernel 做 GPU 解码 benchmark

## v0.1 已完成内容

- `core/quantization.py`：block-wise uint8 量化 / 反量化
- `core/export_format.py`：`.pt` 容器导出
- `core/export_binary.py`：裸二进制 payload 导出
- `pack_example.py`：生成 demo 权重并导出 `.pt + binary payload`
- `kernels/mixed_precision_decode.hip.cpp`：HIP 解码 kernel
- `kernels/memory_pool.hip.cpp`：最小显存池封装
- `host_driver.hip.cpp`：随机数据 HIP benchmark
- `host_driver_payload.hip.cpp`：真实 payload HIP benchmark
- `benchmark_quantization.py`：Python 量化指标 benchmark
- `run_v01.py`：汇总量化结果 + payload benchmark 输出
- `run_v01.ps1`：Windows 一键跑通脚本

## 当前验证结论

这条路线在当前机器上已经跑通：

- 推荐主路线：`block-wise quantization + metadata + HIP fast decode`
- Windows 可用构建方式：`Git Bash + Ninja + ROCm clang++`
- `hipcc.exe` 在带空格路径环境下不够稳，显式 `clang++ -x hip --offload-arch=gfx1151` 更可靠

已跑通的真实 benchmark：

- 量化输入规模：`4096 x 4096`
- `group_size=128`
- 真 payload HIP decode 延迟约：`1.6115 ms`
- 随机输入 HIP decode 延迟约：`1.2972 ms`
- Python 量化压缩比约：`3.76x`
- Python 重建相对误差约：`0.0059`

## 目录结构

- `core/`：压缩、量化、导出逻辑
- `kernels/`：HIP kernel 与显存侧辅助组件
- `results/`：导出样例、报告模板、运行结果
- `build-ninja/`：Windows + Ninja 构建输出目录

## 环境要求

- Windows
- `Git Bash`：`C:\Program Files\Git\bin\bash.exe`
- AMD ROCm：`C:\Program Files\AMD\ROCm\7.1`
- Python 3.12+
- `torch`
- `cmake`
- `ninja`

## 快速开始

### 1. 跑 Python 侧量化与导出

```bash
python pack_example.py
```

输出文件：

- `results/demo_weight.pt`
- `results/demo_weight_bin/meta.txt`
- `results/demo_weight_bin/quantized.bin`
- `results/demo_weight_bin/scales.bin`
- `results/demo_weight_bin/zero_points.bin`

### 2. 构建 HIP payload benchmark

```bash
"C:\Program Files\Git\bin\bash.exe" -lc "cd /c/Users/sonic/.openclaw/workspace/compression-pipeline && cmake -S . -B build-ninja -G Ninja -DHIP_PATH='/c/Program Files/AMD/ROCm/7.1' -DCMAKE_CXX_COMPILER='/c/Program Files/AMD/ROCm/7.1/bin/clang++.exe' -DCMAKE_BUILD_TYPE=Release && cmake --build build-ninja -j1 --target hip_decode_benchmark_payload"
```

### 3. 跑真实 payload benchmark

```bash
"C:\Program Files\Git\bin\bash.exe" -lc "cd /c/Users/sonic/.openclaw/workspace/compression-pipeline/build-ninja && ./hip_decode_benchmark_payload.exe ../results/demo_weight_bin/meta.txt"
```

### 4. 一键生成 v0.1 报告

```powershell
.\run_v01.ps1
```

附加汇总文件：

- `results/v0_1_report.json`

## Qwen3.5-9B 接入准备

当前本机已确认 `Qwopus3.5-9B-v3.Q4_K_M.gguf` 的配置文件指向：`unsloth/Qwen3.5-9B`。

已补好的接入辅助文件：

- `inspect_qwopus_config.py`：从 `config.json` 提取 Qwen3.5-9B 结构参数
- `qwen35_layer_plan.py`：生成推荐导出层名与完整层模式清单
- `find_qwen35_weights.py`：扫描本机常见缓存目录，查找 `Qwen3.5-9B` 原始权重
- `run_qwen35_layer_export.ps1`：拿到原始权重后，一键执行“真实层导出 + HIP payload benchmark`

推荐优先导出的层：

- `model.layers.0.self_attn.q_proj.weight`
- `model.layers.0.self_attn.o_proj.weight`
- `model.layers.0.mlp.gate_proj.weight`
- `model.layers.0.mlp.up_proj.weight`
- `model.layers.0.mlp.down_proj.weight`

如果已经拿到 `Qwen3.5-9B` 的 `.safetensors` 文件，可直接运行：

```powershell
.\run_qwen35_layer_export.ps1 -ModelPath "<your-qwen35-safetensors>" -TensorName "model.layers.0.mlp.down_proj.weight"
```

## Qwen3.5-9B 真实层实验结果

当前已经用真实 `Qwen3.5-9B` 原始权重（目录：`C:\GPT\models\Qwen3.5-9B`）跑通完整闭环：

1. 根据 `model.safetensors.index.json` 自动定位 shard
2. 读取真实 tensor
3. block-wise 量化并导出 `quantized.bin / scales.bin / zero_points.bin / meta.txt`
4. 用 HIP payload benchmark 做 GPU 解码延迟测试
5. 用 HIP payload validate 做 GPU 解码结果回传校验

现有关键脚本：

- `export_real_model_layer.py`：支持直接传模型目录，自动按 index 选 shard
- `run_qwen35_layer_export.ps1`：单层真实 Qwen 导出 + benchmark 入口
- `run_qwen35_layer_sweep.py`：批量多层 sweep，输出压缩误差、GPU decode 延迟、GPU/CPU 校验结果

当前 sweep 结果表位于：

- `results/qwen35_sweep/summary.json`

当前已验证的结论：

- 多层真实 Qwen 权重上，压缩比稳定约 `3.7647x`
- Python reference 误差在约 `0.0060 ~ 0.0065`
- HIP payload decode 延迟在约 `1.8 ms ~ 3.8 ms`
- GPU decode 回传结果与 CPU reference 当前校验为 `0` 误差
- runtime 侧已从单层线性投影验证推进到多层连续前向，并开始引入更真实的 `linear_attn` 参数集合

## Runtime 接入进展

已新增最小 runtime 骨架：

- `runtime/manifest_loader.py`：读取 `manifest.json` 并解析 tensor 文件映射
- `runtime/compressed_tensor.py`：读取 `quantized.bin / scales.bin / zero_points.bin / meta.txt`，支持 CPU reference dequantize 与 `matmul`
- `runtime/minimal_qwen_forward.py`：对单层 `mlp` 和 `linear_attn` 的压缩权重做最小前向，并与原始 `safetensors` 权重输出对比误差
- `runtime/multi_layer_qwen_forward.py`：对多层连续残差路径做最小 runtime 验证；当前 attention 分支已扩展为使用 `linear_attn.in_proj_qkv / in_proj_z / in_proj_a / in_proj_b / conv1d / A_log / dt_bias / norm / out_proj` 的更真实近似线性状态更新

这一步的目标不是立刻做完整聊天 runtime，而是先把“整模压缩资产 → 可执行前向”真正打通。

## 当前交付边界

这是一个可交付的 `v0.1` 原型，不是完整推理框架。当前重点是证明：

1. 压缩格式可定义
2. Python 导出链路可跑
3. HIP 解码 kernel 可真实执行
4. Windows + AMD 平台可建立稳定 benchmark 流程

## 下一步建议

- 接入真实模型权重切片，而不是随机 `torch.randn`
- 增加 GPU 解码后结果回传与数值校验
- 增加端到端统计：原始大小 / 压缩大小 / 传输时间 / decode 时间
- 封装统一 CLI，减少手动命令

## 命名说明

项目现在已经以 `UnifyAI` 目录提供交付。

当前工作区中：

- 新目录名使用 `UnifyAI`
- 旧目录 `compression-pipeline` 仍暂时保留，作为迁移期备份
- 后续确认无误后，可再决定是否删除旧目录
