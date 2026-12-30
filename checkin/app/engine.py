"""Plan engine: a vectorised port of the simulator in ../index.html, plus the
monthly check-in logic built on top of it. No I/O in this module.

One deliberate difference. The simulator's bucket strategy decides where to draw
from using the return of the month that has not happened yet, then applies that
return. Nobody can do that in real life, so here the rule sees the previous
month's return. Pass lookahead=True to reproduce the simulator exactly.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

STRATEGIES = {
    "funding_ratio": "Funding ratio",
    "constant_mix": "Constant mix",
    "bucket": "Bucket / liquidity floor",
}
FREQ = {"monthly": 1, "quarterly": 3, "annually": 12}
N_SIMS = 4000
SEED = 20260430


@dataclass(frozen=True)
class Plan:
    """Rates and fractions are decimals. Defaults are the simulator's."""
    start: str = "2026-04"
    balance: float = 497500
    term_months: int = 300
    current_rate: float = 0.02
    reset: str = "2027-07"
    reset_rate: float = 0.04
    windfall: float = 500000
    initial_payoff: float = 0
    init_inv_frac: float = 0.70
    savings_rate: float = 0.03
    savings_tax: float = 0.0
    inv_mean: float = 0.06
    inv_vol: float = 0.15
    strategy: str = "funding_ratio"
    funding_target: float = 1.30
    funding_band: float = 0.20
    mix_target: float = 0.67
    bucket_months: float = 12
    contrib_amount: float = 100
    contrib_target: str = "investments"
    contrib_freq: str = "monthly"
    income_toward_payment: float = 0

    @property
    def pot0(self):
        return self.windfall - self.initial_payoff

    @property
    def debt0(self):
        return self.balance - self.initial_payoff

    @property
    def net_savings_rate(self):
        return self.savings_rate * (1 - self.savings_tax)

    def contributes(self, m):
        return self.contrib_amount > 0 and m % FREQ[self.contrib_freq] == 0


def month_diff(a, b):
    """Whole months from a to b, both 'YYYY-MM'."""
    (ya, ma), (yb, mb) = (map(int, x.split("-")) for x in (a, b))
    return (yb - ya) * 12 + mb - ma


def add_months(ym, n):
    y, m = map(int, ym.split("-"))
    y, m = divmod(y * 12 + m - 1 + n, 12)
    return f"{y:04d}-{m + 1:02d}"


def payment_for(balance, rate, months):
    if rate == 0:
        return balance / months
    r = rate / 12
    return balance * r / (1 - (1 + r) ** -months)


def build_schedule(balance, months, start, plan):
    """Payments and end-of-month balances for the remaining term."""
    reset_idx = month_diff(start, plan.reset)
    pay, bal_end = np.zeros(months), np.zeros(months)
    bal = balance
    for m in range(months):
        rate = plan.current_rate if m < reset_idx else plan.reset_rate
        interest = bal * rate / 12
        principal = min(payment_for(bal, rate, months - m) - interest, bal)
        pay[m] = interest + principal
        bal -= principal
        bal_end[m] = bal
    return pay, bal_end


def pv_obligations(pay, monthly_rate):
    pv, acc = np.zeros(len(pay)), 0.0
    for m in range(len(pay) - 1, -1, -1):
        acc = (acc + pay[m]) / (1 + monthly_rate)
        pv[m] = acc
    return pv


def inv_fraction(strategy, sav, inv, pay, signal, pv, plan):
    """Share of this month's payment to take from investments (arrays or floats)."""
    pot = sav + inv
    if strategy == "funding_ratio":
        if pv < 0.01:
            return np.full_like(pot, 0.5)
        lo = plan.funding_target - plan.funding_band
        return np.clip((pot / pv - lo) / (2 * plan.funding_band), 0.05, 0.95)
    if strategy == "constant_mix":
        return np.full_like(pot, np.clip(plan.mix_target, 0.05, 0.95))
    if strategy == "bucket":
        share = np.clip(inv / np.maximum(pot, 0.01), 0.05, 0.95)
        down = np.where(sav >= plan.bucket_months * pay, 0.05, share)
        return np.where(pot < 0.01, 0.5, np.where(signal >= 0, 0.90, down))
    raise ValueError(strategy)


def withdraw(sav, inv, pay, frac):
    """Split a payment, covering any shortfall in one pot from the other."""
    from_inv = np.minimum(pay * frac, inv)
    from_sav = np.minimum(pay - from_inv, sav)
    from_inv = np.minimum(pay - from_sav, inv)
    return from_sav, from_inv, pay - from_sav - from_inv


@dataclass
class Sim:
    pots: np.ndarray      # months x sims, pot at the end of each month
    failed: np.ndarray    # sims, True if any payment could not be met in full
    bal_end: np.ndarray
    pay: np.ndarray


def simulate(plan, strategy, sav0, inv0, pay, bal_end, *, first_month=0, signal0=0.0,
             skip_first_contrib=False, n=N_SIMS, seed=SEED, normals=None, lookahead=False):
    months = len(pay)
    pay = np.maximum(pay - plan.income_toward_payment, 0)
    sav_r = plan.net_savings_rate / 12
    pv = pv_obligations(pay, sav_r)
    if normals is None:
        normals = np.random.default_rng(seed).standard_normal((months, n))
    n = normals.shape[1]
    rets = np.exp((plan.inv_mean - 0.5 * plan.inv_vol ** 2) / 12
                  + plan.inv_vol / np.sqrt(12) * normals) - 1

    sav, inv = np.full(n, float(sav0)), np.full(n, float(inv0))
    failed, signal = np.zeros(n, bool), np.full(n, float(signal0))
    pots = np.zeros((months, n))
    for m in range(months):
        if plan.contributes(first_month + m) and not (m == 0 and skip_first_contrib):
            add = np.where(failed, 0, plan.contrib_amount)
            if plan.contrib_target == "investments":
                inv = inv + add
            else:
                sav = sav + add
        if strategy == "constant_mix":
            pot = sav + inv
            inv = np.where(pot > 1, plan.mix_target * pot, inv)
            sav = pot - inv
        r = rets[m]
        frac = inv_fraction(strategy, sav, inv, pay[m], r if lookahead else signal, pv[m], plan)
        from_sav, from_inv, gap = withdraw(sav, inv, pay[m], frac)
        failed |= gap >= 0.01
        sav = np.where(failed, 0, (sav - from_sav) * (1 + sav_r))
        inv = np.where(failed, 0, (inv - from_inv) * (1 + r))
        signal = r
        pots[m] = sav + inv
    return Sim(pots, failed, bal_end, pay)


def percentiles(sim, start):
    """Tidy monthly percentiles for charts and tables."""
    qs = [10, 25, 50, 75, 90]
    return (
        pd.DataFrame(np.percentile(sim.pots, qs, axis=1).T, columns=[f"p{q}" for q in qs])
        .assign(mortgage=sim.bal_end)
        .pipe(lambda d: d.assign(month=pd.period_range(start, periods=len(d), freq="M").to_timestamp()))
    )


# ── Monthly check-in ─────────────────────────────────────────────────────────

@dataclass(frozen=True)
class State:
    """Where things stand on check-in day, before this month's payment."""
    month: str
    savings: float
    investments: float
    mortgage: float
    payment: float | None = None      # actual direct debit, if it differs
    inv_return: float | None = None   # investment return since last check-in

    @property
    def pot(self):
        return self.savings + self.investments


def forward_schedule(plan, state):
    left = plan.term_months - month_diff(plan.start, state.month)
    if left < 1:
        raise ValueError("This check-in is after the end of the mortgage term.")
    if state.mortgage <= 0:
        return np.zeros(left), np.zeros(left)
    pay, bal = build_schedule(state.mortgage, left, state.month, plan)
    if state.payment is not None:
        pay = np.concatenate([[state.payment], pay[1:]])
    return pay, bal


def recommend(plan, state, strategy=None):
    """What the chosen rule says to do this month, in pounds."""
    strategy = strategy or plan.strategy
    gross, _ = forward_schedule(plan, state)
    pay = np.maximum(gross - plan.income_toward_payment, 0)
    due = float(pay[0])
    pv = float(pv_obligations(pay, plan.net_savings_rate / 12)[0])
    sav, inv, pot = state.savings, state.investments, state.pot
    signal = state.inv_return or 0.0
    to_inv = 0.0
    ratio = pot / pv if pv >= 0.01 else None

    if strategy == "constant_mix":
        # Same end state as the simulator (rebalance, then draw in proportion),
        # reached with the smallest possible move: pay from the overweight pot first.
        target_inv = plan.mix_target * max(pot - due, 0)
        from_inv = float(np.clip(inv - target_inv, 0, min(due, inv)))
        from_sav = min(due - from_inv, sav)
        from_inv = min(due - from_sav, inv)
        to_inv = target_inv - (inv - from_inv)
        why = (f"Investments are {inv / pot:.0%} of the pot against a target of {plan.mix_target:.0%}, so the "
               f"payment comes from whichever side is over its share." if pot else "The pot is empty.")
    else:
        frac = float(inv_fraction(strategy, np.float64(sav), np.float64(inv), due, signal, pv, plan))
        from_sav, from_inv, _ = (float(x) for x in withdraw(sav, inv, due, frac))
        if strategy == "funding_ratio":
            lo, hi = plan.funding_target - plan.funding_band, plan.funding_target + plan.funding_band
            if ratio is None:
                why = "There is nothing left to pay."
            else:
                where = ("below the band, so the rule protects investments and spends savings" if ratio <= lo else
                         "above the band, so the rule spends investments" if ratio >= hi else
                         "inside the band, so the rule blends the two")
                why = (f"The pot is {ratio:.2f}x the present value of the remaining payments. "
                       f"That is {where} (band {lo:.2f} to {hi:.2f}).")
        else:
            buffer = sav / due if due else float("inf")
            if signal >= 0:
                move = f"up {signal:.1%}" if state.inv_return is not None else "assumed flat (no earlier check-in)"
                why = f"Investments were {move} last month, so the rule draws mainly from them and keeps the cash buffer."
            elif buffer >= plan.bucket_months:
                why = (f"Investments fell {-signal:.1%} last month and savings cover {buffer:.0f} payments, "
                       f"so the rule draws on savings and avoids selling low.")
            else:
                why = (f"Investments fell {-signal:.1%} last month, but savings cover only {buffer:.0f} payments "
                       f"against a floor of {plan.bucket_months:.0f}, so the rule splits the payment in proportion.")
    return {
        "strategy": strategy, "gross_payment": float(gross[0]), "due": due,
        "from_savings": from_sav, "from_investments": from_inv,
        "shortfall": max(due - from_sav - from_inv, 0.0),
        "move_to_investments": to_inv if abs(to_inv) >= 1 else 0.0,
        "funding_ratio": ratio, "why": why,
    }


def outlook(plan, state, strategy=None, n=N_SIMS):
    """Simulate forward from today's actual balances."""
    pay, bal = forward_schedule(plan, state)
    return simulate(plan, strategy or plan.strategy, state.savings, state.investments, pay, bal,
                    first_month=month_diff(plan.start, state.month),
                    signal0=state.inv_return or 0.0, skip_first_contrib=True, n=n)


def summarise(plan, state, sim):
    fix = month_diff(state.month, plan.reset)
    return {
        "lasts": float(1 - sim.failed.mean()),
        "median_end": float(np.median(sim.pots[-1])),
        "p10_end": float(np.percentile(sim.pots[-1], 10)),
        # End of the month before the new rate starts
        "clear_at_fix": float((sim.pots[fix - 1] >= sim.bal_end[fix - 1]).mean())
        if 1 <= fix <= len(sim.pay) else None,
    }


def original_plan(baseline, n=N_SIMS):
    pay, bal = build_schedule(baseline.debt0, baseline.term_months, baseline.start, baseline)
    return simulate(baseline, baseline.strategy, baseline.pot0 * (1 - baseline.init_inv_frac),
                    baseline.pot0 * baseline.init_inv_frac, pay, bal, n=n)


def position(baseline, sim, state, band=0.05):
    """Compare today's pot with every original path at the same point."""
    m = month_diff(baseline.start, state.month)
    if m <= 0:
        return None
    pots = sim.pots[m - 1]
    near = np.abs(pots - state.pot) <= band * state.pot
    pct = float((pots < state.pot).mean())
    label = ("Well behind plan" if pct < .10 else "Behind plan" if pct < .25 else
             "On track" if pct <= .75 else "Ahead of plan" if pct <= .90 else "Well ahead of plan")
    return {
        "percentile": pct, "label": label, "median": float(np.median(pots)),
        "in_play": int(near.sum()), "total": len(pots),
        "in_play_lasts": float(1 - sim.failed[near].mean()) if near.any() else None,
        "all_lasts": float(1 - sim.failed.mean()),
    }


def lump_sum(plan, state, amount, source):
    """State after paying a lump sum off the mortgage, capped at what is there."""
    held = state.savings if source == "savings" else state.investments
    amount = max(min(amount, held, state.mortgage), 0)
    return amount, State(
        month=state.month, mortgage=state.mortgage - amount, inv_return=state.inv_return,
        savings=state.savings - (amount if source == "savings" else 0),
        investments=state.investments - (amount if source == "investments" else 0))
