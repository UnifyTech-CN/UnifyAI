from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit('usage: python inspect_qwopus_config.py <config.json>')

    path = Path(sys.argv[1])
    data = json.loads(path.read_text(encoding='utf-8'))
    text = data['text_config']

    print(f"model_name={data.get('model_name')}")
    print(f"model_type={data.get('model_type')}")
    print(f"architectures={data.get('architectures')}")
    print(f"torch_dtype={data.get('torch_dtype')}")
    print(f"num_hidden_layers={text.get('num_hidden_layers')}")
    print(f"hidden_size={text.get('hidden_size')}")
    print(f"intermediate_size={text.get('intermediate_size')}")
    print(f"num_attention_heads={text.get('num_attention_heads')}")
    print(f"num_key_value_heads={text.get('num_key_value_heads')}")
    print(f"max_position_embeddings={text.get('max_position_embeddings')}")
    print(f"layer_types={text.get('layer_types')}")

    print('\nexpected_tensor_shapes:')
    hidden = int(text['hidden_size'])
    intermediate = int(text['intermediate_size'])
    print(f"- self_attn.q_proj.weight ~= ({hidden}, {hidden})")
    print(f"- self_attn.k_proj.weight ~= ({hidden}, {hidden})")
    print(f"- self_attn.v_proj.weight ~= ({hidden}, {hidden})")
    print(f"- self_attn.o_proj.weight ~= ({hidden}, {hidden})")
    print(f"- mlp.gate_proj.weight ~= ({intermediate}, {hidden})")
    print(f"- mlp.up_proj.weight ~= ({intermediate}, {hidden})")
    print(f"- mlp.down_proj.weight ~= ({hidden}, {intermediate})")


if __name__ == '__main__':
    main()
