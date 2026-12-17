from escala.config import SHAPES, TOKENS_PER_STEP
from escala.flops import flops_per_token, non_embedding_params, swiglu_hidden, total_params
from escala.plan import MIN_STEPS, build_plan, shard


def test_swiglu_hidden_is_multiple_of_64_and_near_8_3():
    for s in SHAPES:
        h = swiglu_hidden(s.d_model)
        assert h % 64 == 0 and abs(h - 8 * s.d_model / 3) < 64


def test_param_count_formula():
    # d=128, L=4: por camada 4·128² + 3·128·384 + 2·128 = 213.248 → 4 camadas + norma final
    s = next(x for x in SHAPES if x.name == "xxs")
    assert non_embedding_params(s) == 4 * (4 * 128 * 128 + 3 * 128 * 384 + 2 * 128) + 128
    assert total_params(s) == non_embedding_params(s) + 8192 * 128


def test_flops_per_token_is_about_6n_for_big_models():
    s = SHAPES[-1]
    ratio = flops_per_token(s) / (6 * non_embedding_params(s))
    assert 1.0 < ratio < 1.5  # vocabulário e atenção somam um pouco a mais


def test_plan_respects_budget_and_limits():
    runs = build_plan("base")
    assert len(runs) >= 15
    for r in runs:
        spent = r.steps * TOKENS_PER_STEP * flops_per_token(r.shape)
        assert spent <= r.compute * 1.0001 and spent > r.compute * 0.97
        assert r.steps >= MIN_STEPS
    budgets = {r.compute for r in runs}
    for c in budgets:
        assert sum(r.compute == c for r in runs) >= 3  # parábola precisa de 3 pontos


def test_shards_split_everything_with_balanced_compute():
    runs = build_plan("base")
    a, b = shard(runs, 0, 2), shard(runs, 1, 2)
    assert sorted(r.run_id for r in a + b) == sorted(r.run_id for r in runs)
    ca, cb = sum(r.compute for r in a), sum(r.compute for r in b)
    assert abs(ca - cb) / (ca + cb) < 0.25
