"""Plano IsoFLOP: para cada orçamento de computação, uma faixa de tamanhos de modelo.

Abordagem 2 de Hoffmann et al. (2022, "Chinchilla"): treinar vários tamanhos com o
mesmo número de FLOPs e achar o tamanho que dá a menor perda.
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass

from escala.config import PHASES, SHAPES, TOKENS_PER_STEP, ModelShape
from escala.flops import flops_per_token, non_embedding_params, tokens_for_budget, total_params

MIN_STEPS = 150          # menos que isso não dá uma curva de treino confiável
MIN_TOKENS_PER_PARAM = 1.5
MAX_TOKENS_PER_PARAM = 400
TARGET_TOKENS_PER_PARAM = 20  # perto do ótimo de Chinchilla: centraliza a faixa


@dataclass(frozen=True)
class Run:
    run_id: str
    shape: ModelShape
    compute: float
    tokens: int
    steps: int

    @property
    def params(self) -> int:
        return non_embedding_params(self.shape)

    def to_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "shape": self.shape.to_dict(),
            "compute": self.compute,
            "tokens": self.tokens,
            "steps": self.steps,
            "params_non_embedding": self.params,
            "params_total": total_params(self.shape),
            "flops_per_token": flops_per_token(self.shape),
        }


def fmt_compute(c: float) -> str:
    exp = int(math.floor(math.log10(c)))
    mant = c / 10**exp
    return f"{mant:g}e{exp}"


def runs_for_budget(compute: float, per_budget: int = 5) -> list[Run]:
    candidates = []
    for shape in SHAPES:
        tokens = tokens_for_budget(shape, compute)
        ratio = tokens / total_params(shape)
        steps = tokens // TOKENS_PER_STEP
        if steps < MIN_STEPS or not MIN_TOKENS_PER_PARAM <= ratio <= MAX_TOKENS_PER_PARAM:
            continue
        distance = abs(math.log(ratio / TARGET_TOKENS_PER_PARAM))
        candidates.append((distance, shape, tokens, steps))
    chosen = sorted(candidates, key=lambda c: c[0])[:per_budget]
    chosen.sort(key=lambda c: non_embedding_params(c[1]))
    return [Run(f"C{fmt_compute(compute)}_{s.name}", s, compute, t, st) for _, s, t, st in chosen]


def build_plan(phase: str, per_budget: int = 5) -> list[Run]:
    budgets = PHASES[phase]
    if phase == "smoke":
        shape = SHAPES[0]
        tokens = TOKENS_PER_STEP * 40
        return [Run("smoke_xxs", shape, budgets[0], tokens, 40)]
    runs: list[Run] = []
    for c in budgets:
        runs.extend(runs_for_budget(c, per_budget))
    return runs


def shard(runs: list[Run], index: int, count: int) -> list[Run]:
    """Divide os treinos entre GPUs equilibrando a computação total (guloso)."""
    loads = [0.0] * count
    buckets: list[list[Run]] = [[] for _ in range(count)]
    for run in sorted(runs, key=lambda r: -r.compute):
        k = loads.index(min(loads))
        buckets[k].append(run)
        loads[k] += run.compute
    return sorted(buckets[index], key=lambda r: r.compute)


def main() -> None:
    ap = argparse.ArgumentParser(description="Mostra o plano de treinos de uma fase")
    ap.add_argument("--phase", default="base", choices=list(PHASES))
    ap.add_argument("--tflops", type=float, default=8.0, help="desempenho efetivo estimado por GPU (TFLOPS)")
    ap.add_argument("--gpus", type=int, default=2)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    runs = build_plan(args.phase)
    if args.json:
        print(json.dumps([r.to_dict() for r in runs], indent=2))
        return
    total = sum(r.compute for r in runs)
    print(f"Fase '{args.phase}': {len(runs)} treinos, {total:.2e} FLOPs no total")
    print(f"{'treino':<14}{'N (não-emb)':>14}{'tokens':>14}{'tok/param':>11}{'passos':>9}")
    for r in runs:
        print(f"{r.run_id:<14}{r.params:>14,}{r.tokens:>14,}{r.tokens / total_params(r.shape):>11.1f}{r.steps:>9,}")
    hours = total / (args.tflops * 1e12 * args.gpus) / 3600
    print(f"Tempo estimado: ~{hours:.1f} h com {args.gpus} GPU(s) a {args.tflops:g} TFLOPS efetivos cada")


if __name__ == "__main__":
    main()
