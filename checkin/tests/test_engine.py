import json
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from app import engine as e

HERE = Path(__file__).parent
SIMULATOR = HERE.parents[1] / "index.html"
PLAN = e.Plan()


@pytest.mark.skipif(not shutil.which("node") or not SIMULATOR.exists(), reason="needs node and the simulator")
def test_matches_the_simulator_path_for_path():
    n, months = 200, 300
    z = np.random.default_rng(1).standard_normal((n, months))
    out = subprocess.run(["node", HERE / "parity.js", SIMULATOR], text=True, capture_output=True, check=True,
                         input=json.dumps({"n": n, "normals": z.ravel().tolist()})).stdout
    js = json.loads(out)
    pay, bal = e.build_schedule(PLAN.debt0, 300, PLAN.start, PLAN)
    for s in e.STRATEGIES:
        sim = e.simulate(PLAN, s, 150000, 350000, pay, bal, normals=z.T, lookahead=True)
        srt = np.sort(sim.pots, axis=1)
        np.testing.assert_allclose(pay, js[s]["pay"], rtol=1e-9)
        np.testing.assert_allclose(srt[:, n // 2], js[s]["p50"], rtol=1e-7, atol=0.02)
        np.testing.assert_allclose(srt[:, n // 10], js[s]["p10"], rtol=1e-7, atol=0.02)
        assert sim.failed.mean() == pytest.approx(js[s]["ins"])


def st(sav=150000, inv=350000, **k):
    return e.State(month="2026-10", savings=sav, investments=inv, mortgage=490000, **k)


@pytest.mark.parametrize("s", e.STRATEGIES)
@pytest.mark.parametrize("sav,inv", [(150000, 350000), (0, 350000), (150000, 0), (500, 700), (0, 0)])
def test_draws_add_up_and_never_overdraw(s, sav, inv):
    r = e.recommend(PLAN, st(sav, inv, inv_return=-0.03), s)
    assert r["from_savings"] + r["from_investments"] + r["shortfall"] == pytest.approx(r["due"])
    assert -1e-9 <= r["from_savings"] <= sav + 1e-6 and -1e-9 <= r["from_investments"] <= inv + 1e-6
    if r["shortfall"] > 0.01:
        assert sav + inv < r["due"]


def test_constant_mix_lands_on_target():
    r = e.recommend(PLAN, st(100000, 400000), "constant_mix")
    inv = 400000 - r["from_investments"] + r["move_to_investments"]
    assert inv == pytest.approx(0.67 * (500000 - r["due"]))
    assert r["move_to_investments"] < 0  # overweight, so sell


def test_bucket_uses_last_months_return():
    up = e.recommend(PLAN, st(inv_return=0.02), "bucket")
    down = e.recommend(PLAN, st(inv_return=-0.02), "bucket")
    thin = e.recommend(PLAN, st(sav=5000, inv_return=-0.02), "bucket")
    assert up["from_investments"] == pytest.approx(0.90 * up["due"])
    assert down["from_investments"] == pytest.approx(0.05 * down["due"])
    assert thin["from_investments"] == pytest.approx(0.95 * thin["due"])


def test_position_is_ranked_against_original_paths():
    sim = e.original_plan(PLAN)
    med = float(np.median(sim.pots[5]))
    assert e.position(PLAN, sim, st(0, med))["label"] == "On track"
    assert e.position(PLAN, sim, st(0, med * 0.7))["label"] == "Well behind plan"
    assert e.position(PLAN, sim, e.State("2026-04", 150000, 350000, 497500)) is None


def test_income_reduces_draw_and_lump_sum_is_capped():
    base = e.recommend(PLAN, st())
    assert e.recommend(replace(PLAN, income_toward_payment=500), st())["due"] == pytest.approx(base["due"] - 500)
    amount, after = e.lump_sum(PLAN, st(sav=1000), 5000, "savings")
    assert (amount, after.savings, after.mortgage) == (1000, 0, 489000)


def test_paid_off_mortgage_and_term_end():
    s = e.State("2026-10", 1000, 1000, 0)
    assert e.recommend(PLAN, s)["due"] == 0
    assert e.outlook(PLAN, s, n=50).failed.sum() == 0
    with pytest.raises(ValueError):
        e.recommend(PLAN, e.State("2051-04", 1, 1, 1))
