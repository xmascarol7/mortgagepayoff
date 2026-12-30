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
    pay, bal = e.build_schedule(PLAN.balance, 300, PLAN.start, PLAN)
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


def test_a_big_rise_kills_every_path_that_fell():
    """Investments up 10% in month one."""
    s0 = e.State("2026-04", 150000, 350000, 497500)
    pay, bal = e.forward_schedule(PLAN, s0)
    sim = e.outlook(PLAN, s0, "bucket", n=20000)
    r = e.recommend(PLAN, s0, "bucket")
    now = e.State("2026-05", (150000 - r["from_savings"]) * 1.0025, (350000 - r["from_investments"]) * 1.10, bal[0])
    alive, hist = e.track_paths(PLAN, "2026-04", sim.pots, bal, [s0, now])
    assert 0 < alive.sum() < 20000 and hist[0]["alive"] == alive.sum()
    assert sim.pots[0][alive].min() > s0.pot


def test_dead_paths_stay_dead():
    pots = np.array([[100.0, 120, 100], [100, 100, 160]])
    states = [e.State("2026-05", 100, 0, 50), e.State("2026-06", 100, 0, 40)]
    alive, hist = e.track_paths(PLAN, "2026-04", pots, np.array([50.0, 40]), states)
    assert alive.tolist() == [True, False, False]
    assert [h["alive"] for h in hist] == [2, 1]


def test_lump_sum_does_not_kill_paths():
    pots = np.array([[100.0, 80]])
    alive, _ = e.track_paths(PLAN, "2026-04", pots, np.array([50.0]), [e.State("2026-05", 80, 0, 30)])
    assert alive.tolist() == [True, False]


def test_streamed_draws_equal_a_full_matrix():
    s = st()
    pay, bal = e.forward_schedule(PLAN, s)
    z = np.random.default_rng(e.SEED).standard_normal((len(pay), 50))
    a = e.simulate(PLAN, "bucket", 1e5, 4e5, pay, bal, n=50)
    np.testing.assert_array_equal(a.pots, e.simulate(PLAN, "bucket", 1e5, 4e5, pay, bal, normals=z).pots)


@pytest.mark.parametrize("to", e.STRATEGIES)
def test_switch_needs(to):
    text = " ".join(e.switch_needs(replace(PLAN, strategy="funding_ratio"), st(sav=5000), to))
    assert "from savings" in text
    if to == "bucket":
        assert "short, so sell" in text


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


def test_this_months_income_only_changes_this_month():
    p = replace(PLAN, income_toward_payment=400)
    r = e.recommend(p, st(inv_return=-0.02, income=1000), "bucket")
    assert r["due"] == pytest.approx(r["gross_payment"] - 1000)
    assert r["usual_draw"] == pytest.approx(r["gross_payment"] - 400)
    assert r["from_savings"] == pytest.approx(0.95 * r["due"])
    pay = e.net_of_income(p, np.array([2000.0, 2000, 300]), 1000)
    assert pay.tolist() == [1000, 1600, 0]
    assert e.recommend(PLAN, st(income=99999))["due"] == 0


def test_cash_floor_uses_a_usual_month():
    """Paying nearly everything from income once must not make a thin buffer look healthy."""
    r = e.recommend(PLAN, st(sav=5000, inv_return=-0.02, income=2000), "bucket")
    assert r["from_investments"] == pytest.approx(0.95 * r["due"])


def test_extra_income_does_not_change_which_paths_live():
    pots, bal = np.array([[100.0, 120]]), np.array([50.0])
    plain, _ = e.track_paths(PLAN, "2026-04", pots, bal, [e.State("2026-05", 100, 0, 50)])
    richer, _ = e.track_paths(PLAN, "2026-04", pots, bal, [e.State("2026-05", 120, 0, 50)], [20.0])
    assert plain.tolist() == richer.tolist() == [True, False]
