"""Restore or verify the vocabulary artifact used by the saved LSTM.

Retraining writes both model artifacts together. This utility is intentionally
conservative: it refuses to overwrite an existing mapping with different IDs.
"""

import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
CORPUS_PATH = PROJECT_ROOT / "data/corpus.txt"
VOCAB_PATH = PROJECT_ROOT / "models/char_vocab.json"


def build_vocabulary(text):
    return {
        character: index
        for index, character in enumerate(sorted(set(text)))
    }


def main():
    text = CORPUS_PATH.read_text(encoding="utf-8")
    char_to_idx = build_vocabulary(text)

    if VOCAB_PATH.exists():
        existing_char_to_idx = json.loads(
            VOCAB_PATH.read_text(encoding="utf-8")
        )
        if existing_char_to_idx != char_to_idx:
            raise ValueError(
                "Refusing to change character IDs without retraining the LSTM"
            )

    VOCAB_PATH.parent.mkdir(parents=True, exist_ok=True)
    VOCAB_PATH.write_text(
        json.dumps(
            char_to_idx,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        f"Verified {len(char_to_idx)} characters at {VOCAB_PATH}"
    )


if __name__ == "__main__":
    main()
