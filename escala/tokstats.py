"""Compara o tokenizador em português (BPE 8k) com o do GPT-2 (50k, treinado em inglês).

    python -m escala.tokstats
Gera results/tokenizer_stats.json com a fertilidade (tokens por palavra) e exemplos.
"""
from __future__ import annotations

import json
import re

import numpy as np

from escala.config import DATA_DIR, RESULTS_DIR

EXAMPLES = [
    "A inteligência artificial está transformando a ciência no Brasil.",
    "Ouro Preto foi a capital de Minas Gerais até 1897.",
    "As estrelas de bário revelam a nucleossíntese de uma companheira.",
    "Paralelepípedo, desenvolvimento e responsabilidade são palavras longas.",
]
WORD = re.compile(r"\w+", re.UNICODE)


def spans(tok, text: str) -> list[str]:
    enc = tok.encode(text)
    return [text[a:b] for a, b in enc.offsets]


def fertility(tok, texts: list[str]) -> dict:
    tokens = words = chars = nbytes = 0
    for t in texts:
        tokens += len(tok.encode(t).ids)
        words += len(WORD.findall(t))
        chars += len(t)
        nbytes += len(t.encode("utf-8"))
    return {"tokens_per_word": tokens / words, "chars_per_token": chars / tokens,
            "bytes_per_token": nbytes / tokens, "tokens": tokens, "words": words}


def main(sample_tokens: int = 400_000) -> None:
    from tokenizers import Tokenizer

    pt = Tokenizer.from_file(str(DATA_DIR / "tokenizer.json"))
    gpt2 = Tokenizer.from_pretrained("gpt2")
    val = np.memmap(DATA_DIR / "val.bin", dtype=np.uint16, mode="r")[:sample_tokens]
    eot = pt.token_to_id("<|fim|>")
    text = pt.decode([int(i) for i in val if i != eot])
    texts = [p for p in text.split("\n") if len(p) > 40]
    out = {
        "pt_bpe": {"name": "BPE português (8.192)", "vocab": pt.get_vocab_size(), **fertility(pt, texts)},
        "gpt2": {"name": "GPT-2 (50.257, inglês)", "vocab": gpt2.get_vocab_size(), **fertility(gpt2, texts)},
        "examples": [{"text": t, "pt_bpe": spans(pt, t), "gpt2": spans(gpt2, t)} for t in EXAMPLES],
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "tokenizer_stats.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for k in ("pt_bpe", "gpt2"):
        s = out[k]
        print(f"{s['name']}: {s['tokens_per_word']:.2f} tokens/palavra · {s['chars_per_token']:.2f} caracteres/token")


if __name__ == "__main__":
    main()
