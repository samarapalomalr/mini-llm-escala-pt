"""Contagem de parâmetros e de FLOPs (sem PyTorch, para planejar e testar)."""
from __future__ import annotations

from escala.config import CONTEXT, VOCAB_SIZE, ModelShape


def swiglu_hidden(d_model: int) -> int:
    """Largura da camada SwiGLU: 8/3·d arredondado para múltiplo de 64 (como no LLaMA)."""
    h = int(8 * d_model / 3)
    return 64 * ((h + 63) // 64)


def non_embedding_params(shape: ModelShape) -> int:
    """Parâmetros fora dos embeddings (N de Kaplan et al.).

    Por camada: atenção 4·d² (q, k, v, saída), SwiGLU 3·d·h e duas RMSNorm (2·d).
    Mais a RMSNorm final.
    """
    d, h = shape.d_model, swiglu_hidden(shape.d_model)
    per_layer = 4 * d * d + 3 * d * h + 2 * d
    return shape.n_layer * per_layer + d


def embedding_params(shape: ModelShape, vocab: int = VOCAB_SIZE) -> int:
    """Embeddings de tokens (a matriz de saída é a mesma, amarrada)."""
    return vocab * shape.d_model


def total_params(shape: ModelShape, vocab: int = VOCAB_SIZE) -> int:
    return non_embedding_params(shape) + embedding_params(shape, vocab)


def flops_per_token(shape: ModelShape, ctx: int = CONTEXT, vocab: int = VOCAB_SIZE) -> float:
    """FLOPs de treino por token (ida + volta ≈ 3 × ida).

    ida ≈ 2·(N_não-emb + d·V) para as multiplicações de matrizes (inclui a projeção final no vocabulário)
          + 2·n_layer·ctx·d para a atenção (QKᵀ e softmax·V, na média sobre as posições com máscara causal).
    """
    n = non_embedding_params(shape)
    forward = 2 * (n + shape.d_model * vocab) + 2 * shape.n_layer * ctx * shape.d_model
    return 3.0 * forward


def tokens_for_budget(shape: ModelShape, compute: float) -> int:
    return int(compute / flops_per_token(shape))
