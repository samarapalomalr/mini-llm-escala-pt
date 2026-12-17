"""Resultados simulados a partir de uma lei conhecida.

Servem para testar o ajuste (ele precisa recuperar os parâmetros verdadeiros) e para o site
funcionar antes dos treinos reais. Tudo o que sai daqui é marcado com "simulated": true.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from escala.config import TOKENS_PER_STEP
from escala.plan import build_plan

TRUE_LAW = {"E": 1.9, "A": 150.0, "alpha": 0.34, "B": 430.0, "beta": 0.31}


def law(N, D, p=TRUE_LAW):
    return p["E"] + p["A"] / N ** p["alpha"] + p["B"] / D ** p["beta"]


def simulate(phases=("base", "extra"), noise: float = 0.006, seed: int = 0) -> list[dict]:
    rng = np.random.default_rng(seed)
    out = []
    for phase in phases:
        for run in build_plan(phase):
            d = run.to_dict()
            N = d["params_non_embedding"]
            fpt = d["flops_per_token"]
            steps = run.steps
            curve, evals = [], []
            for k in np.unique(np.geomspace(10, steps, 60).astype(int)):
                tokens = int(k) * TOKENS_PER_STEP
                # perda ao longo do treino: lei com D = tokens vistos, mais o “joelho” do aquecimento
                base = law(N, max(tokens, 1e5)) + 0.4 * np.exp(-k / 40)
                curve.append({"step": int(k), "tokens": tokens, "flops": tokens * fpt,
                              "train_loss": round(float(base * (1 + rng.normal(0, 0.004))), 4)})
            for k in np.linspace(steps / 30, steps, 30).astype(int):
                tokens = int(k) * TOKENS_PER_STEP
                v = law(N, tokens) + 0.4 * np.exp(-k / 40)
                evals.append({"step": int(k), "tokens": tokens, "flops": tokens * fpt,
                              "val_loss": round(float(v * (1 + rng.normal(0, noise / 2))), 4)})
            final = float(law(N, run.tokens) * (1 + rng.normal(0, noise)))
            evals[-1]["val_loss"] = round(final, 4)
            out.append({
                **d, "tokens_seen": steps * TOKENS_PER_STEP, "final_val_loss": round(final, 5),
                "final_bpb": round(final / np.log(2) / 4.3, 5), "curve": curve, "evals": evals,
                "seconds": None, "achieved_tflops": None, "device": "simulado",
                "samples": [], "simulated": True,
            })
    return out


def write(dir_: Path) -> None:
    dir_.mkdir(parents=True, exist_ok=True)
    for r in simulate():
        (dir_ / f"{r['run_id']}.json").write_text(json.dumps(r, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    import sys

    write(Path(sys.argv[1] if len(sys.argv) > 1 else "results_simulados"))
