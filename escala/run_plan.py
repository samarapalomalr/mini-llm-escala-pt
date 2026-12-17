"""Executa uma fase do plano numa GPU, pulando os treinos que já terminaram.

Com duas GPUs (Kaggle T4 ×2), rode dois processos, um por GPU:
    CUDA_VISIBLE_DEVICES=0 python -m escala.run_plan --phase base --shard 0 --of 2 &
    CUDA_VISIBLE_DEVICES=1 python -m escala.run_plan --phase base --shard 1 --of 2 &
"""
from __future__ import annotations

import argparse
import json
import time
import traceback

from escala.config import RESULTS_DIR
from escala.plan import PHASES, build_plan, shard


def main() -> None:
    ap = argparse.ArgumentParser(description="Executa os treinos de uma fase")
    ap.add_argument("--phase", default="base", choices=[p for p in PHASES if p != "smoke"])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--of", type=int, default=1)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-checkpoints", action="store_true")
    args = ap.parse_args()

    from escala.train import train  # importa torch só aqui

    runs = shard(build_plan(args.phase), args.shard, args.of)
    print(f"GPU {args.shard}: {len(runs)} treinos → {[r.run_id for r in runs]}", flush=True)
    log = RESULTS_DIR / f"log_{args.phase}_{args.shard}.jsonl"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    for run in runs:
        if (RESULTS_DIR / f"{run.run_id}.json").exists():
            print(f"⏭️  {run.run_id} já terminou", flush=True)
            continue
        t0 = time.time()
        try:
            res = train(run, device=args.device, save_checkpoint=not args.no_checkpoints)
            entry = {"run_id": run.run_id, "ok": True, "val_loss": res["final_val_loss"], "minutes": round((time.time() - t0) / 60, 1)}
        except Exception as exc:  # um treino com problema não derruba os outros
            traceback.print_exc()
            entry = {"run_id": run.run_id, "ok": False, "error": repr(exc)}
        with open(log, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
    print(f"GPU {args.shard}: fase '{args.phase}' concluída", flush=True)


if __name__ == "__main__":
    main()
