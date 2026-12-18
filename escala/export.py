"""Junta os resultados, ajusta as leis de escala e gera site/data/results.json.

    python -m escala.export                    # usa results/
    python -m escala.export --simulated        # dados simulados (para desenvolver o site)
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from escala import fit
from escala.config import CONTEXT, RESULTS_DIR, SITE_DATA, TOKENS_PER_STEP, VOCAB_SIZE

T4_TFLOPS = 8.0  # desempenho efetivo típico medido numa T4 (atualizado com o valor real se houver)


def load_runs(results_dir: Path) -> list[dict]:
    runs = []
    for p in sorted(results_dir.glob("C*.json")):
        runs.append(json.loads(p.read_text(encoding="utf-8")))
    return runs


def downsample(points: list[dict], keep: int = 90) -> list[dict]:
    if len(points) <= keep:
        return points
    idx = np.unique(np.geomspace(1, len(points), keep).astype(int) - 1)
    return [points[i] for i in idx]


def with_total_params(runs: list[dict]) -> list[dict]:
    """Cópia dos treinos em que N passa a ser o total de parâmetros (com embeddings), como no Chinchilla."""
    return [{**r, "params_non_embedding": r.get("params_total") or r["params_non_embedding"]} for r in runs]


def build(runs: list[dict], simulated: bool, tokenizer_stats: dict | None, meta: dict | None) -> dict:
    # Análise principal com o total de parâmetros (recomendação de Pearce & Song, 2024);
    # a contagem sem embeddings (estilo Kaplan, 2020) fica como comparação.
    total = with_total_params(runs)
    a2 = fit.approach2(total)
    a3 = fit.approach3(total)
    a2_ne = fit.approach2(runs)
    a3_ne = fit.approach3(runs)
    budgets = sorted({r["compute"] for r in runs})
    measured = [r["achieved_tflops"] for r in runs if r.get("achieved_tflops")]
    tflops = float(np.median(measured)) if measured else T4_TFLOPS
    best = min(runs, key=lambda r: r["final_val_loss"])
    out = {
        "simulated": simulated,
        "generated_at": time.strftime("%Y-%m-%d %H:%M"),
        "setup": {"context": CONTEXT, "vocab": VOCAB_SIZE, "tokens_per_step": TOKENS_PER_STEP,
                  "dataset": (meta or {}).get("dataset", "wikimedia/wikipedia:20231101.pt"),
                  "train_tokens": (meta or {}).get("train", {}).get("tokens"),
                  "bytes_per_token": (meta or {}).get("val", {}).get("bytes_per_token")},
        "summary": {
            "runs": len(runs), "budgets": budgets, "total_flops": float(sum(r["compute"] for r in runs)),
            "gpu_hours": float(sum(r["seconds"] for r in runs if r.get("seconds")) / 3600) or None,
            "median_tflops": tflops, "best_run": best["run_id"], "best_loss": best["final_val_loss"],
            "best_bpb": best.get("final_bpb"),
        },
        "runs": [{
            "run_id": r["run_id"], "shape": r["shape"], "compute": r["compute"],
            "params": r["params_non_embedding"], "params_total": r.get("params_total"),
            "tokens": r["tokens_seen"], "tokens_per_param": r["tokens_seen"] / r["params_non_embedding"],
            "final_val_loss": r["final_val_loss"], "final_bpb": r.get("final_bpb"),
            "epochs": r.get("epochs"), "seconds": r.get("seconds"), "achieved_tflops": r.get("achieved_tflops"),
            "curve": [{"flops": c["flops"], "loss": c["train_loss"]} for c in downsample(r["curve"])],
            "evals": [{"flops": e["flops"], "loss": e["val_loss"]} for e in r["evals"]],
            "samples": r.get("samples", []),
        } for r in sorted(runs, key=lambda r: (r["compute"], r["params_non_embedding"]))],
        "param_count": "total",
        "approach2": a2,
        "approach3": a3,
        "approach2_non_embedding": a2_ne,
        "approach3_non_embedding": a3_ne,
        "references": {"kaplan_a": 0.73, "chinchilla_a": 0.49, "porian_corrected_a": 0.60},
        "allocation": [fit.optimal_allocation(a3, c) for c in np.geomspace(1e14, 1e19, 21)],
        "envelope": fit.envelope(runs),
        "chinchilla": fit.CHINCHILLA,
        "tokenizer": tokenizer_stats,
    }
    return out


def clean_json(o):
    if isinstance(o, float):
        return None if not math.isfinite(o) else float(f"{o:.6g}")
    if isinstance(o, dict):
        return {k: clean_json(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean_json(v) for v in o]
    if isinstance(o, (np.floating,)):
        return clean_json(float(o))
    if isinstance(o, (np.integer,)):
        return int(o)
    return o


def main() -> None:
    ap = argparse.ArgumentParser(description="Gera os dados do site")
    ap.add_argument("--results", type=Path, default=RESULTS_DIR)
    ap.add_argument("--simulated", action="store_true", help="usa resultados simulados")
    ap.add_argument("--out", type=Path, default=SITE_DATA / "results.json")
    args = ap.parse_args()
    if args.simulated:
        from escala.synthetic import simulate
        runs, tok_stats, meta = simulate(), None, None
    else:
        runs = load_runs(args.results)
        if len(runs) < 6:
            raise SystemExit(f"Só {len(runs)} treinos em {args.results}: rode a fase 'base' primeiro")
        p = args.results / "tokenizer_stats.json"
        tok_stats = json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
        candidates = [args.results / "meta.json", Path(args.results).parent / "data" / "meta.json"]
        mp = next((c for c in candidates if c.exists()), None)
        meta = json.loads(mp.read_text(encoding="utf-8")) if mp else None
    data = clean_json(build(runs, args.simulated, tok_stats, meta))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    a2, a3 = data["approach2"], data["approach3"]
    print(f"✅ {args.out} ({args.out.stat().st_size / 1024:.0f} KB) · {len(runs)} treinos")
    for label, k in (("total de parâmetros", "approach2"), ("sem embeddings", "approach2_non_embedding")):
        law = data[k].get("n_opt_law")
        if law:
            print(f"IsoFLOP ({label}): N_opt ∝ C^{law['exponent']:.2f} · D_opt ∝ C^{data[k]['d_opt_law']['exponent']:.2f}")
    print(f"L(N,D) = {a3['E']:.2f} + {a3['A']:.0f}/N^{a3['alpha']:.2f} + {a3['B']:.0f}/D^{a3['beta']:.2f} "
          f"(erro médio {100 * a3['mean_rel_error']:.1f}%)")


if __name__ == "__main__":
    main()
