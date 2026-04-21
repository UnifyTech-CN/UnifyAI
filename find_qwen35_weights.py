from __future__ import annotations

from pathlib import Path


CANDIDATE_ROOTS = [
    Path(r'C:\Users\sonic\.cache\huggingface\hub'),
    Path(r'C:\Users\sonic\.lmstudio\models'),
]

KEYWORDS = [
    'Qwen3.5-9B',
    'Qwen3_5',
    'models--Qwen--Qwen3.5-9B',
    'models--unsloth--Qwen3.5-9B',
    'unsloth\\Qwen3.5-9B',
    'unsloth/Qwen3.5-9B',
]

WEIGHT_SUFFIXES = {'.safetensors', '.bin', '.pth', '.pt'}


def is_relevant(path: Path) -> bool:
    path_str = str(path)
    return any(keyword in path_str for keyword in KEYWORDS)


def main() -> None:
    hits: list[Path] = []
    for root in CANDIDATE_ROOTS:
        if not root.exists():
            continue
        for path in root.rglob('*'):
            if path.is_file() and path.suffix.lower() in WEIGHT_SUFFIXES and is_relevant(path):
                hits.append(path)
            elif path.is_file() and path.name == 'config.json' and is_relevant(path):
                hits.append(path)

    if not hits:
        print('no_qwen35_weights_found')
        return

    for hit in hits:
        print(hit)


if __name__ == '__main__':
    main()
