import json

import numpy as np
import pytest

from escala import fit
from escala.export import build, clean_json
from escala.synthetic import TRUE_LAW, simulate


@pytest.fixture(scope="module")
def runs():
    return simulate()


def test_isoflop_finds_interior_minimum_that_grows_with_compute(runs):
    fits = fit.isoflop_fits(runs)
    assert len(fits) == 5
    assert all(not f.at_edge for f in fits)
    n = [f.n_opt for f in fits]
    assert all(b > a for a, b in zip(n, n[1:]))


def test_approach3_recovers_the_true_law(runs):
    a3 = fit.approach3(runs)
    assert abs(a3["alpha"] - TRUE_LAW["alpha"]) < 0.05
    assert abs(a3["beta"] - TRUE_LAW["beta"]) < 0.05
    assert abs(a3["E"] - TRUE_LAW["E"]) < 0.15
    assert a3["mean_rel_error"] < 0.01
    true_a = TRUE_LAW["beta"] / (TRUE_LAW["alpha"] + TRUE_LAW["beta"])
    assert abs(a3["a"] - true_a) < 0.06


def test_power_law_exact():
    x = np.array([1e15, 1e16, 1e17])
    p = fit.power_law(x, 3 * x**0.5)
    assert abs(p["exponent"] - 0.5) < 1e-9 and p["r2"] > 0.999999


def test_allocation_is_consistent_with_compute(runs):
    a3 = fit.approach3(runs)
    al = fit.optimal_allocation(a3, 1e18)
    assert abs(6 * al["n_opt"] * al["d_opt"] / 1e18 - 1) < 1e-6


def test_envelope_is_monotonic(runs):
    env = fit.envelope(runs)
    losses = [e["val_loss"] for e in env]
    assert all(b < a for a, b in zip(losses, losses[1:]))


def test_export_is_valid_json(runs):
    data = clean_json(build(runs, True, None, None))
    text = json.dumps(data)
    assert "NaN" not in text and "Infinity" not in text
    assert data["summary"]["runs"] == len(runs)
    assert len(data["allocation"]) == 21 and data["param_count"] == "total"
