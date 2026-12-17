"""Preparação dos dados: Wikipédia em português → tokenizador BPE → arquivos binários de tokens.

    python -m escala.data                 # baixa, treina o tokenizador e tokeniza tudo
    python -m escala.data --max-docs 20000  # versão rápida para testar

Saída em data/:
    tokenizer.json   BPE em nível de byte, 8.192 tokens, treinado em português
    train.bin        tokens de treino (uint16)
    val.bin          tokens de validação (uint16)
    meta.json        contagens de documentos, bytes e tokens (para calcular bits por byte)
"""
from __future__ import annotations

import argparse
import json
import random
import re
import time
from pathlib import Path

import numpy as np

from escala.config import DATA_DIR, VAL_TOKENS, VOCAB_SIZE

DATASET = "wikimedia/wikipedia"
CONFIG = "20231101.pt"
EOT = "<|fim|>"  # separador entre artigos
MIN_CHARS = 300

_SPACES = re.compile(r"[ \t]+")
_LINES = re.compile(r"\n{3,}")


def clean(text: str) -> str:
    text = _SPACES.sub(" ", text)
    text = _LINES.sub("\n\n", text)
    return text.strip()


def load_articles(max_docs: int | None = None) -> list[str]:
    from datasets import load_dataset

    print(f"Baixando {DATASET} ({CONFIG})…", flush=True)
    ds = load_dataset(DATASET, CONFIG, split="train")
    docs = []
    for row in ds:
        text = clean(row["text"])
        if len(text) >= MIN_CHARS:
            docs.append(text)
        if max_docs and len(docs) >= max_docs:
            break
    print(f"{len(docs):,} artigos com pelo menos {MIN_CHARS} caracteres", flush=True)
    return docs


def train_tokenizer(docs: list[str], out: Path, vocab_size: int = VOCAB_SIZE, sample: int = 200_000):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=[EOT],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        min_frequency=2,
        show_progress=True,
    )
    rng = random.Random(0)
    subset = docs if len(docs) <= sample else rng.sample(docs, sample)
    tok.train_from_iterator(subset, trainer=trainer, length=len(subset))
    tok.save(str(out))
    print(f"Tokenizador salvo em {out} ({tok.get_vocab_size()} tokens)", flush=True)
    return tok


def encode_to_bin(tok, docs: list[str], path: Path, batch: int = 2048) -> dict:
    """Tokeniza os documentos (separados por <|fim|>) e grava em uint16."""
    eot = tok.token_to_id(EOT)
    assert tok.get_vocab_size() <= 65_536, "uint16 exige vocabulário de até 65.536 tokens"
    n_tokens = 0
    n_bytes = 0
    with open(path, "wb") as f:
        for i in range(0, len(docs), batch):
            chunk = docs[i : i + batch]
            encs = tok.encode_batch(chunk)
            ids = []
            for e in encs:
                ids.extend(e.ids)
                ids.append(eot)
            arr = np.asarray(ids, dtype=np.uint16)
            arr.tofile(f)
            n_tokens += arr.size
            n_bytes += sum(len(t.encode("utf-8")) + 1 for t in chunk)
            if (i // batch) % 50 == 0:
                print(f"  {path.name}: {i + len(chunk):,}/{len(docs):,} documentos, {n_tokens:,} tokens", flush=True)
    return {"documents": len(docs), "tokens": n_tokens, "bytes": n_bytes}


def prepare(max_docs: int | None = None, out_dir: Path = DATA_DIR) -> dict:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    docs = load_articles(max_docs)
    random.Random(42).shuffle(docs)

    tok_path = out_dir / "tokenizer.json"
    tok = train_tokenizer(docs, tok_path)

    # validação: artigos inteiros até ~VAL_TOKENS (estimando ~4 bytes por token)
    val_docs, size = [], 0
    while docs and size < VAL_TOKENS * 4:
        d = docs.pop()
        val_docs.append(d)
        size += len(d.encode("utf-8"))

    meta = {
        "dataset": f"{DATASET}:{CONFIG}",
        "vocab_size": tok.get_vocab_size(),
        "eot_id": tok.token_to_id(EOT),
        "val": encode_to_bin(tok, val_docs, out_dir / "val.bin"),
        "train": encode_to_bin(tok, docs, out_dir / "train.bin"),
    }
    for split in ("train", "val"):
        m = meta[split]
        m["bytes_per_token"] = m["bytes"] / m["tokens"]
    meta["minutes"] = round((time.time() - t0) / 60, 1)
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2), flush=True)
    return meta


class TokenStream:
    """Amostra janelas aleatórias de um arquivo de tokens (sem carregar tudo na memória)."""

    def __init__(self, path: Path, context: int, seed: int = 0):
        self.data = np.memmap(path, dtype=np.uint16, mode="r")
        self.context = context
        self.rng = np.random.default_rng(seed)
        if len(self.data) <= context + 1:
            raise ValueError(f"{path} tem poucos tokens ({len(self.data)})")

    def batch(self, size: int) -> tuple[np.ndarray, np.ndarray]:
        starts = self.rng.integers(0, len(self.data) - self.context - 1, size=size)
        x = np.stack([self.data[s : s + self.context] for s in starts]).astype(np.int64)
        y = np.stack([self.data[s + 1 : s + 1 + self.context] for s in starts]).astype(np.int64)
        return x, y

    def fixed_batches(self, size: int, count: int, seed: int = 1234):
        """Os mesmos lotes de validação para todos os modelos (comparação justa)."""
        rng = np.random.default_rng(seed)
        out = []
        for _ in range(count):
            starts = rng.integers(0, len(self.data) - self.context - 1, size=size)
            x = np.stack([self.data[s : s + self.context] for s in starts]).astype(np.int64)
            y = np.stack([self.data[s + 1 : s + 1 + self.context] for s in starts]).astype(np.int64)
            out.append((x, y))
        return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepara os dados da Wikipédia em português")
    ap.add_argument("--max-docs", type=int, default=None, help="limita o número de artigos (teste rápido)")
    ap.add_argument("--out", type=Path, default=DATA_DIR)
    args = ap.parse_args()
    prepare(args.max_docs, args.out)


if __name__ == "__main__":
    main()
