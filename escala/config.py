"""Configurações compartilhadas: formas dos modelos, contexto, vocabulário e caminhos."""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(os.getenv("ESCALA_ROOT", Path(__file__).resolve().parents[1]))
DATA_DIR = Path(os.getenv("ESCALA_DATA", ROOT / "data"))
RESULTS_DIR = Path(os.getenv("ESCALA_RESULTS", ROOT / "results"))
SITE_DATA = ROOT / "site" / "data"

VOCAB_SIZE = 8192        # BPE treinado em português
CONTEXT = 512            # tokens por sequência
TOKENS_PER_STEP = 64 * CONTEXT  # 32.768 tokens por passo de otimização (igual para todos)
VAL_TOKENS = 2_000_000   # tokens reservados para validação


@dataclass(frozen=True)
class ModelShape:
    name: str
    d_model: int
    n_layer: int
    n_head: int

    def to_dict(self) -> dict:
        return asdict(self)


# Família de modelos (estilo LLaMA: RMSNorm, RoPE, SwiGLU, embeddings amarrados).
# Proporção d_model / n_layer entre ~32 e ~64, como nos estudos de escala.
SHAPES: list[ModelShape] = [
    ModelShape("xxxs", 96, 3, 3),
    ModelShape("xxs", 128, 4, 4),
    ModelShape("xs", 192, 4, 4),
    ModelShape("s", 256, 5, 4),
    ModelShape("sm", 320, 6, 5),
    ModelShape("m", 384, 8, 6),
    ModelShape("ml", 512, 8, 8),
    ModelShape("l", 640, 10, 10),
    ModelShape("xl", 768, 12, 12),
]
SHAPES_BY_NAME = {s.name: s for s in SHAPES}

# Orçamentos de computação (FLOPs) de cada fase do estudo.
PHASES: dict[str, list[float]] = {
    "smoke": [3e12],
    "base": [1e15, 3e15, 1e16, 3e16],
    "extra": [1e17],
}
