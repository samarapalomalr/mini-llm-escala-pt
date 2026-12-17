"""Treina um modelo com um orçamento fixo de FLOPs e salva a curva, a perda final e amostras.

    python -m escala.train --run C1e15_xs        # um treino do plano
    python -m escala.train --smoke                # teste rápido de ponta a ponta (~1 min)
"""
from __future__ import annotations

import argparse
import json
import math
import time
import zlib
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

from escala.config import CONTEXT, DATA_DIR, RESULTS_DIR, TOKENS_PER_STEP
from escala.data import EOT, TokenStream
from escala.model import GPT
from escala.plan import PHASES, Run, build_plan

PROMPTS = [
    "O Brasil é",
    "A teoria da relatividade",
    "Ouro Preto é uma cidade",
    "Em 1969, o homem",
    "A inteligência artificial",
]


def micro_batch(d_model: int) -> int:
    if d_model <= 256:
        return 64
    if d_model <= 512:
        return 32
    return 16


def learning_rate(d_model: int) -> float:
    """Pico da taxa de aprendizado: modelos menores aguentam taxas maiores."""
    return float(min(3e-3, max(6e-4, 1.5e-3 * math.sqrt(512 / d_model))))


def lr_at(step: int, total: int, peak: float, warmup: int) -> float:
    """Aquecimento linear e decaimento cosseno até 10% do pico, no fim do treino (como em Chinchilla)."""
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return peak * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))


def autocast_setup(device: str):
    if device.startswith("cuda"):
        # bf16 só em GPUs Ampere ou mais novas (A100, L4, H100); na T4 seria emulado e lento
        if torch.cuda.get_device_capability()[0] >= 8:
            return torch.autocast("cuda", dtype=torch.bfloat16), None
        return torch.autocast("cuda", dtype=torch.float16), torch.amp.GradScaler("cuda")
    return nullcontext(), None


@torch.no_grad()
def evaluate(model, batches, device, ctx) -> float:
    model.eval()
    losses = []
    for x, y in batches:
        with ctx:
            _, loss = model(torch.from_numpy(x).to(device), torch.from_numpy(y).to(device))
        losses.append(loss.item())
    model.train()
    return float(np.mean(losses))


def samples(model, tok, device, ctx, max_new: int = 60) -> list[dict]:
    out = []
    eot = tok.token_to_id(EOT)
    torch.manual_seed(7)
    for prompt in PROMPTS:
        ids = torch.tensor([tok.encode(prompt).ids], dtype=torch.long, device=device)
        with ctx:
            res = model.generate(ids, max_new, temperature=0.8, top_k=50, eot_id=eot)
        text = tok.decode(res[0].tolist()[ids.size(1):]).replace(EOT, "").strip()
        out.append({"prompt": prompt, "text": text})
    return out


def train(run: Run, device: str = "cuda", data_dir: Path = DATA_DIR, results_dir: Path = RESULTS_DIR,
          save_checkpoint: bool = True, log_every: int = 25, quiet: bool = False) -> dict:
    from tokenizers import Tokenizer

    torch.manual_seed(0)
    results_dir.mkdir(parents=True, exist_ok=True)
    meta = json.loads((data_dir / "meta.json").read_text(encoding="utf-8"))
    tok = Tokenizer.from_file(str(data_dir / "tokenizer.json"))
    train_stream = TokenStream(data_dir / "train.bin", CONTEXT, seed=zlib.crc32(run.run_id.encode()))
    val_stream = TokenStream(data_dir / "val.bin", CONTEXT)

    shape = run.shape
    model = GPT(shape, vocab=meta["vocab_size"]).to(device)
    counts = model.count_params()
    micro = micro_batch(shape.d_model)
    accum = TOKENS_PER_STEP // (micro * CONTEXT)
    peak = learning_rate(shape.d_model)
    warmup = int(min(max(50, 0.02 * run.steps), 0.1 * run.steps))
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        (no_decay if p.ndim < 2 else decay).append(p)
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
        lr=peak, betas=(0.9, 0.95), eps=1e-8, fused=device.startswith("cuda"),
    )
    ctx, scaler = autocast_setup(device)
    val_small = val_stream.fixed_batches(micro, max(1, 160 // micro))     # ~160 sequências
    val_full = val_stream.fixed_batches(micro, max(1, 1600 // micro))     # ~1.600 sequências (≈ 820 mil tokens)
    eval_every = max(25, run.steps // 30)

    curve, evals = [], []
    t0 = time.time()
    smooth = None
    for step in range(run.steps):
        lr = lr_at(step, run.steps, peak, warmup)
        for g in opt.param_groups:
            g["lr"] = lr
        total_loss = 0.0
        for _ in range(accum):
            x, y = train_stream.batch(micro)
            x = torch.from_numpy(x).to(device, non_blocking=True)
            y = torch.from_numpy(y).to(device, non_blocking=True)
            with ctx:
                _, loss = model(x, y)
            loss = loss / accum
            total_loss += loss.item()
            (scaler.scale(loss) if scaler else loss).backward()
        if scaler:
            scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if scaler:
            scaler.step(opt)
            scaler.update()
        else:
            opt.step()
        opt.zero_grad(set_to_none=True)

        smooth = total_loss if smooth is None else 0.95 * smooth + 0.05 * total_loss
        tokens = (step + 1) * TOKENS_PER_STEP
        if (step + 1) % log_every == 0 or step + 1 == run.steps:
            curve.append({"step": step + 1, "tokens": tokens, "flops": tokens * run.to_dict()["flops_per_token"], "train_loss": round(smooth, 4)})
        if (step + 1) % eval_every == 0 and step + 1 < run.steps:
            vl = evaluate(model, val_small, device, ctx)
            evals.append({"step": step + 1, "tokens": tokens, "flops": tokens * run.to_dict()["flops_per_token"], "val_loss": round(vl, 4)})
            if not quiet:
                rate = tokens / (time.time() - t0)
                eta = (run.steps - step - 1) * TOKENS_PER_STEP / rate / 60
                print(f"[{run.run_id}] passo {step + 1}/{run.steps} · treino {smooth:.3f} · val {vl:.3f} · "
                      f"{rate / 1e3:.0f}k tok/s · faltam {eta:.1f} min", flush=True)

    seconds = time.time() - t0
    final_loss = evaluate(model, val_full, device, ctx)
    bpb = final_loss / math.log(2) / meta["val"]["bytes_per_token"]
    tokens_seen = run.steps * TOKENS_PER_STEP
    result = {
        **run.to_dict(),
        "params_measured": counts,
        "micro_batch": micro,
        "grad_accum": accum,
        "peak_lr": peak,
        "warmup_steps": warmup,
        "tokens_seen": tokens_seen,
        "flops_actual": tokens_seen * run.to_dict()["flops_per_token"],
        "epochs": tokens_seen / meta["train"]["tokens"],
        "final_val_loss": round(final_loss, 5),
        "final_bpb": round(bpb, 5),
        "curve": curve,
        "evals": evals + [{"step": run.steps, "tokens": tokens_seen, "flops": tokens_seen * run.to_dict()["flops_per_token"], "val_loss": round(final_loss, 4)}],
        "seconds": round(seconds, 1),
        "tokens_per_second": round(tokens_seen / seconds),
        "achieved_tflops": round(tokens_seen * run.to_dict()["flops_per_token"] / seconds / 1e12, 2),
        "device": torch.cuda.get_device_name(0) if device.startswith("cuda") else device,
        "samples": samples(model, tok, device, ctx),
    }
    (results_dir / f"{run.run_id}.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    if save_checkpoint:
        ckpt_dir = results_dir / "checkpoints"
        ckpt_dir.mkdir(exist_ok=True)
        state = {k: v.half() for k, v in model.state_dict().items()}
        torch.save({"shape": shape.to_dict(), "vocab": meta["vocab_size"], "state_dict": state}, ckpt_dir / f"{run.run_id}.pt")
    if not quiet:
        print(f"✅ {run.run_id}: val {final_loss:.4f} · {bpb:.3f} bits/byte · {seconds / 60:.1f} min · "
              f"{result['achieved_tflops']} TFLOPS", flush=True)
    return result


def find_run(run_id: str) -> Run:
    for phase in PHASES:
        for r in build_plan(phase):
            if r.run_id == run_id:
                return r
    raise SystemExit(f"Treino '{run_id}' não está em nenhuma fase do plano")


def main() -> None:
    ap = argparse.ArgumentParser(description="Treina um modelo do plano")
    ap.add_argument("--run", help="id do treino (veja python -m escala.plan)")
    ap.add_argument("--smoke", action="store_true", help="teste rápido de ponta a ponta")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    if args.smoke:
        train(build_plan("smoke")[0], device=args.device, results_dir=RESULTS_DIR / "smoke", save_checkpoint=False, log_every=5)
    else:
        train(find_run(args.run), device=args.device)


if __name__ == "__main__":
    main()
