"""Ajuste das leis de escala (só NumPy e SciPy).

Abordagem 2 (IsoFLOP): para cada orçamento C, ajusta uma parábola da perda em função de log N
e acha o tamanho ótimo N_opt(C). Depois ajusta N_opt ∝ C^a e D_opt ∝ C^b.

Abordagem 3 (forma paramétrica): L(N, D) = E + A/N^α + B/D^β, ajustada com perda de Huber
sobre o log da perda, como em Hoffmann et al. (2022).
"""
from __future__ import annotations

import itertools
import math
import warnings
from dataclasses import asdict, dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

CHINCHILLA = {"a": 0.49, "b": 0.51, "alpha": 0.34, "beta": 0.28, "E": 1.69, "tokens_per_param": 20}


@dataclass
class IsoFlop:
    compute: float
    coeffs: list[float]      # perda = c2·x² + c1·x + c0, com x = log10(N)
    n_opt: float
    d_opt: float
    loss_opt: float
    points: int
    at_edge: bool            # o mínimo caiu fora da faixa medida (extrapolação)


def _points(runs):
    N = np.array([r["params_non_embedding"] for r in runs], float)
    D = np.array([r["tokens_seen"] for r in runs], float)
    L = np.array([r["final_val_loss"] for r in runs], float)
    C = np.array([r["compute"] for r in runs], float)
    return N, D, L, C


def isoflop_fits(runs: list[dict]) -> list[IsoFlop]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # avisos de condicionamento do polyfit com poucos pontos
        return _isoflop_fits(runs)


def _isoflop_fits(runs: list[dict]) -> list[IsoFlop]:
    groups: dict[float, list[dict]] = {}
    for r in runs:
        groups.setdefault(float(r["compute"]), []).append(r)
    fits = []
    for c, rs in sorted(groups.items()):
        if len(rs) < 3:
            continue
        N, D, L, _ = _points(rs)
        if len(np.unique(N)) < 3:
            continue  # uma parábola precisa de pelo menos 3 tamanhos diferentes
        x = np.log10(N)
        m = x.mean()  # centraliza para o ajuste ficar bem condicionado
        q2, q1, q0 = np.polyfit(x - m, L, 2)
        if q2 <= 0:
            continue  # sem curvatura para cima: não há mínimo confiável
        # volta para a forma em x = log10(N): perda = c2·x² + c1·x + c0
        c2, c1, c0 = q2, q1 - 2 * q2 * m, q2 * m * m - q1 * m + q0
        x_opt = -c1 / (2 * c2)
        at_edge = not (x.min() <= x_opt <= x.max())
        # D cai com N dentro do mesmo orçamento: interpola log D × log N
        k1, k0c = np.polyfit(x - m, np.log10(D), 1)
        k0 = k0c - k1 * m
        fits.append(IsoFlop(
            compute=c, coeffs=[float(c2), float(c1), float(c0)],
            n_opt=float(10**x_opt), d_opt=float(10 ** (k1 * x_opt + k0)),
            loss_opt=float(c2 * x_opt**2 + c1 * x_opt + c0),
            points=len(rs), at_edge=bool(at_edge),
        ))
    return fits


def power_law(xs, ys) -> dict:
    """y = k · x^e, ajustado em log-log. Devolve expoente, coeficiente e R²."""
    lx, ly = np.log10(xs), np.log10(ys)
    e, lk = np.polyfit(lx, ly, 1)
    pred = e * lx + lk
    ss_res = float(np.sum((ly - pred) ** 2))
    ss_tot = float(np.sum((ly - ly.mean()) ** 2)) or 1e-12
    return {"exponent": float(e), "coef": float(10**lk), "r2": 1 - ss_res / ss_tot}


def approach2(runs: list[dict], bootstrap: int = 300, seed: int = 0) -> dict:
    fits = isoflop_fits(runs)
    good = [f for f in fits if not f.at_edge] or fits
    out = {"isoflops": [asdict(f) for f in fits]}
    if len(good) < 2:
        return out
    C = np.array([f.compute for f in good])
    n_law = power_law(C, np.array([f.n_opt for f in good]))
    d_law = power_law(C, np.array([f.d_opt for f in good]))
    l_law = power_law(C, np.array([f.loss_opt for f in good]))
    out.update({"n_opt_law": n_law, "d_opt_law": d_law, "loss_law": l_law,
                "tokens_per_param": [f.d_opt / f.n_opt for f in good]})
    # intervalo de confiança por bootstrap (reamostra os treinos dentro de cada orçamento)
    rng = np.random.default_rng(seed)
    groups: dict[float, list[dict]] = {}
    for r in runs:
        groups.setdefault(float(r["compute"]), []).append(r)
    a_s, b_s = [], []
    for _ in range(bootstrap):
        sample = []
        for rs in groups.values():
            idx = rng.integers(0, len(rs), len(rs))
            sample.extend(rs[i] for i in idx)
        fs = [f for f in isoflop_fits(sample) if not f.at_edge]
        if len(fs) >= 2:
            cs = np.array([f.compute for f in fs])
            a_s.append(power_law(cs, np.array([f.n_opt for f in fs]))["exponent"])
            b_s.append(power_law(cs, np.array([f.d_opt for f in fs]))["exponent"])
    if len(a_s) >= 20:
        out["n_opt_law"]["ci95"] = [float(np.percentile(a_s, 2.5)), float(np.percentile(a_s, 97.5))]
        out["d_opt_law"]["ci95"] = [float(np.percentile(b_s, 2.5)), float(np.percentile(b_s, 97.5))]
        out["bootstrap_samples"] = len(a_s)
    return out


def _huber(r, delta):
    a = np.abs(r)
    return np.where(a <= delta, 0.5 * r * r, delta * (a - 0.5 * delta))


def approach3(runs: list[dict], delta: float = 1e-3) -> dict:
    """L(N, D) = E + A/N^α + B/D^β, com a, b, e = log A, log B, log E."""
    N, D, L, _ = _points(runs)
    lN, lD, lL = np.log(N), np.log(D), np.log(L)

    def objective(p):
        a, b, e, alpha, beta = p
        pred = logsumexp(np.stack([a - alpha * lN, b - beta * lD, np.full_like(lN, e)]), axis=0)
        return float(np.sum(_huber(pred - lL, delta)))

    best = None
    grid = itertools.product([0, 5, 10, 20], [0, 5, 10, 20], [-0.5, 0.5, 1.0],
                             [0.2, 0.6, 1.2], [0.2, 0.6, 1.2])
    for init in grid:
        res = minimize(objective, np.array(init, float), method="L-BFGS-B",
                       bounds=[(-5, 40), (-5, 40), (-3, 3), (0.01, 3), (0.01, 3)])
        if best is None or res.fun < best.fun:
            best = res
    a, b, e, alpha, beta = best.x
    A, B, E = math.exp(a), math.exp(b), math.exp(e)
    pred = E + A / N**alpha + B / D**beta
    rel = np.abs(pred - L) / L
    G = (alpha * A / (beta * B)) ** (1 / (alpha + beta))
    return {
        "E": E, "A": A, "B": B, "alpha": float(alpha), "beta": float(beta),
        # alocação ótima com C ≈ 6·N·D: N_opt = G·(C/6)^(β/(α+β)), D_opt = G⁻¹·(C/6)^(α/(α+β))
        "G": float(G), "a": float(beta / (alpha + beta)), "b": float(alpha / (alpha + beta)),
        "mean_rel_error": float(rel.mean()), "max_rel_error": float(rel.max()),
        "objective": float(best.fun),
    }


def predict(fit3: dict, N: float, D: float) -> float:
    return fit3["E"] + fit3["A"] / N ** fit3["alpha"] + fit3["B"] / D ** fit3["beta"]


def optimal_allocation(fit3: dict, compute: float) -> dict:
    n = fit3["G"] * (compute / 6) ** fit3["a"]
    d = (compute / 6) ** fit3["b"] / fit3["G"]
    return {"compute": compute, "n_opt": n, "d_opt": d, "loss": predict(fit3, n, d), "tokens_per_param": d / n}


def envelope(runs: list[dict]) -> list[dict]:
    """Fronteira eficiente: menor perda de validação já atingida até cada nível de FLOPs."""
    pts = []
    for r in runs:
        for e in r.get("evals", []):
            pts.append((e["flops"], e["val_loss"], r["run_id"]))
    pts.sort()
    out, best = [], math.inf
    for f, l, rid in pts:
        if l < best:
            best = l
            out.append({"flops": f, "val_loss": l, "run_id": rid})
    return out
