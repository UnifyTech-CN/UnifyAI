# AMD/HIP Kernel Skeletons

当前目录先放最小可编译骨架，目标是把“压缩权重 → GPU 上解码 → 半精度输出”这条链路搭出来。

## 文件

- `mixed_precision_decode.hip.cpp`：按 group 读取 `scale + zero_point`，把 `uint8` 权重恢复为 `half`
- `memory_pool.hip.cpp`：一个最小可用的 HIP 显存池包装

## 设计意图

- 先把解码路径独立出来，避免一开始就和完整推理框架深度耦合
- 先做 `int8 -> fp16`，后面再扩展到 `fp8 / nf4 / block-wise hybrid`
- 为后续 benchmark 提供稳定入口

## 下一步

- 增加 host-side benchmark driver
- 接上 `core/quantization.py` 导出的 block-wise 压缩表示
- 对齐 `scale + zero_point + uint8 payload` 的内存布局
- 在 `AMD Ryzen AI Max+ 395` 上测试 group size、block size、访存模式
