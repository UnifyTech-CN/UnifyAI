from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit('usage: python qwen35_layer_plan.py <config.json>')

    path = Path(sys.argv[1])
    data = json.loads(path.read_text(encoding='utf-8'))
    text = data['text_config']

    hidden = int(text['hidden_size'])
    intermediate = int(text['intermediate_size'])
    layers = int(text['num_hidden_layers'])

    print('qwen35_export_candidates:')
    print('- priority_1: model.layers.0.self_attn.q_proj.weight -> (%d, %d)' % (hidden, hidden))
    print('- priority_2: model.layers.0.self_attn.o_proj.weight -> (%d, %d)' % (hidden, hidden))
    print('- priority_3: model.layers.0.mlp.gate_proj.weight -> (%d, %d)' % (intermediate, hidden))
    print('- priority_4: model.layers.0.mlp.up_proj.weight -> (%d, %d)' % (intermediate, hidden))
    print('- priority_5: model.layers.0.mlp.down_proj.weight -> (%d, %d)' % (hidden, intermediate))
    print()
    print('all_layer_patterns:')
    for idx in range(layers):
        print(f'- model.layers.{idx}.self_attn.q_proj.weight')
        print(f'- model.layers.{idx}.self_attn.k_proj.weight')
        print(f'- model.layers.{idx}.self_attn.v_proj.weight')
        print(f'- model.layers.{idx}.self_attn.o_proj.weight')
        print(f'- model.layers.{idx}.mlp.gate_proj.weight')
        print(f'- model.layers.{idx}.mlp.up_proj.weight')
        print(f'- model.layers.{idx}.mlp.down_proj.weight')


if __name__ == '__main__':
    main()
