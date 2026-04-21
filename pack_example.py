from pathlib import Path

import torch

from core.export_binary import export_quantized_binary
from core.export_format import PackedTensorHeader, save_packed_tensor
from core.quantization import BlockwiseQuantizer, QuantizationConfig


def main():
    tensor = torch.randn(4096, 4096, dtype=torch.float32)
    quantizer = BlockwiseQuantizer(QuantizationConfig(num_bits=8, group_size=128))
    packed = quantizer.quantize(tensor)

    header = PackedTensorHeader(
        name="demo_weight",
        shape=tuple(tensor.shape),
        group_size=128,
        num_bits=8,
        dtype=str(tensor.dtype),
    )

    out_path = Path("results/demo_weight.pt")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_packed_tensor(out_path, header, packed)

    binary_dir = Path("results/demo_weight_bin")
    exported = export_quantized_binary(binary_dir, packed)

    print(f"saved torch package to {out_path}")
    print(f"saved binary payload to {binary_dir}")
    for key, value in exported.items():
        print(f"- {key}: {value}")


if __name__ == "__main__":
    main()
