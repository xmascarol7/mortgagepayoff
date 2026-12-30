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
    "bucket": "Cash buffer",
}
FREQ = {"monthly": 1, "quarterly": 3, "annually": 12}
N_SIMS = 20_000    # fresh look from today
N_LOCKED = 100_000  # the projection locked at the first check-in
SEED = 20260430


@dataclass(frozen=True)
class Plan:
    """Rates and fractions are decimals. Defaults are the simulator's."""
    start: str = "2026-04"
    balance: float = 497500           # at the start month
    term_months: int = 300
    current_rate: float = 0.02
    reset: str = "2027-07"
    reset_rate: float = 0.04
    savings_rate: float = 0.03
    savings_tax: float = 0.0
    inv_mean: float = 0.06
    inv_vol: float = 0.15
    strategy: str = "bucket"
    funding_target: float = 1.30
    funding_band: float = 0.20
    mix_target: float = 0.67
    bucket_months: float = 12
    contrib_amount: float = 100
    contrib_target: str = "investments"
    contrib_freq: str = "monthly"
    income_toward_payment: float = 0  # a typical month; each check-in can say otherwise
    tolerance: float = 0.05           # how far a locked path may be from the real pot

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


def net_of_income(plan, pay, income0=None):
    """What the pot has to find each month: income0 this month, the typical amount after that."""
    net = np.maximum(pay - plan.income_toward_payment, 0)
    if income0 is not None and len(pay):
        net[0] = max(pay[0] - income0, 0)
    return net


def pv_obligations(pay, monthly_rate):
    pv, acc = np.zeros(len(pay)), 0.0
    for m in range(len(pay) - 1, -1, -1):
        acc = (acc + pay[m]) / (1 + monthly_rate)
        pv[m] = acc
    return pv


def inv_fraction(strategy, sav, inv, pay, signal, pv, plan):
    """Share of this month's draw to take from investments (arrays or floats).

    pay is a usual month's draw, which sizes the cash floor."""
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
             skip_first_contrib=False, income0=None, n=N_SIMS, seed=SEED, normals=None, lookahead=False,
             out=None):
    months = len(pay)
    usual = np.maximum(pay - plan.income_toward_payment, 0)
    pay = net_of_income(plan, pay, income0)
    sav_r = plan.net_savings_rate / 12
    pv = pv_obligations(pay, sav_r)
    rng = np.random.default_rng(seed)
    if normals is not None:
        n = normals.shape[1]
    drift, vol = (plan.inv_mean - 0.5 * plan.inv_vol ** 2) / 12, plan.inv_vol / np.sqrt(12)

    sav, inv = np.full(n, float(sav0)), np.full(n, float(inv0))
    failed, signal = np.zeros(n, bool), np.full(n, float(signal0))
    pots = np.zeros((months, n)) if out is None else out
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
        # Drawn month by month so 100,000 paths fit in a NAS's memory
        r = np.exp(drift + vol * (rng.standard_normal(n) if normals is None else normals[m])) - 1
        frac = inv_fraction(strategy, sav, inv, usual[m], r if lookahead else signal, pv[m], plan)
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
    income: float | None = None       # put towards this month's payment, if not the typical amount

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
    pay = net_of_income(plan, gross, state.income)
    due, usual = float(pay[0]), max(float(gross[0]) - plan.income_toward_payment, 0)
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
        frac = float(inv_fraction(strategy, np.float64(sav), np.float64(inv), usual, signal, pv, plan))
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
            buffer = sav / usual if usual else float("inf")
            if signal >= 0:
                why = (f"Investments were up {signal:.1%} last month, so the rule draws mainly from them and keeps the cash buffer."
                       if state.inv_return is not None else
                       "With no earlier check-in to compare, investments are taken as flat, so the rule draws mainly from them. "
                       "If they fell last month, enter the return under Anything unusual in step 2.")
            elif buffer >= plan.bucket_months:
                why = (f"Investments fell {-signal:.1%} last month and savings cover {'every' if usual == 0 else f'{buffer:.0f}'} payments, "
                       f"so the rule draws on savings and avoids selling low.")
            else:
                why = (f"Investments fell {-signal:.1%} last month, but savings cover only {buffer:.0f} payments "
                       f"against a floor of {plan.bucket_months:.0f}, so the rule splits the payment in proportion.")
    return {
        "strategy": strategy, "gross_payment": float(gross[0]), "due": due, "usual_draw": usual,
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
                    signal0=state.inv_return or 0.0, skip_first_contrib=True, income0=state.income, n=n)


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


# ── Locked projection: which paths are still alive ───────────────────────────

def tolerance_at(plan, months):
    """The allowance widens with the square root of time, as the paths themselves do, up to three times
    the starting value. A fixed one would kill almost every path within two years."""
    return plan.tolerance * min(np.sqrt(months), 3)


def comparable_pot(state, locked_mortgage, extra_income=0.0):
    """The pot as it would be with the mortgage payments and income the lock assumed. Paying a lump sum
    off the mortgage then does not look like a loss, nor a month paid from salary like a gain."""
    return state.pot + locked_mortgage - state.mortgage - extra_income


def track_paths(plan, lock_month, pots, bal_end, states, extra_income=None):
    """Compare every locked path with each check-in in turn. A path that is ever too far away is dead for good.

    pots[k] is the end of month k after the lock, which is what the check-in in month k + 1 sees."""
    alive, history = np.ones(pots.shape[1], bool), []
    for s, extra in zip(states, extra_income or [0.0] * len(states), strict=True):
        k = month_diff(lock_month, s.month)
        if not 1 <= k <= len(pots):
            continue
        actual, row = comparable_pot(s, bal_end[k - 1], extra), np.asarray(pots[k - 1])
        tol = tolerance_at(plan, k)
        alive &= np.abs(row - actual) <= tol * max(actual, 0)
        history.append({"month": s.month, "actual": float(actual), "tolerance": float(tol), "alive": int(alive.sum()),
                        "percentile": float((row < actual).mean()), "median": float(np.median(row))})
    return alive, history


def switch_needs(plan, state, to):
    """What moving to another rule takes, starting with this month."""
    now, new = recommend(plan, state), recommend(plan, state, to)
    pounds = lambda v: f"£{abs(v):,.0f}"
    out = [f"This month's payment would come {pounds(new['from_investments'])} from investments and "
           f"{pounds(new['from_savings'])} from savings, instead of {pounds(now['from_investments'])} and "
           f"{pounds(now['from_savings'])}."]
    if to == "constant_mix":
        move = new["move_to_investments"]
        if move:
            out.append(f"Move {pounds(move)} {'from savings into investments' if move > 0 else 'out of investments into savings'} "
                       f"now, to hold {plan.mix_target:.0%} in investments.")
        out.append("Rebalance every month after that, buying after falls and selling after rises.")
        if move > 0:
            out.append("Buying inside an ISA uses your yearly allowance. Anything over it goes in a taxable account.")
    elif to == "bucket":
        floor = plan.bucket_months * new["usual_draw"]
        gap = floor - state.savings
        out.append(f"Keep {pounds(floor)} in savings ({plan.bucket_months:.0f} payments). "
                   + (f"You are {pounds(gap)} short, so sell that much first." if gap > 0
                      else f"You have {pounds(state.savings)}, so there is nothing to move."))
        out.append("Each month, check whether investments rose or fell before choosing where to draw from.")
    else:
        if new["funding_ratio"]:
            pot = state.pot / new["funding_ratio"] * plan.funding_target
            out.append(f"No money to move. Its target is a pot of {pounds(pot)}, and you are {pounds(pot - state.pot)} "
                       f"{'below' if pot > state.pot else 'above'} that.")
        out.append(f"Below {plan.funding_target - plan.funding_band:.2f}x cover it spends nearly all savings first, "
                   "so your cash cushion shrinks and you end up more exposed to the market.")
    if new["move_to_investments"] < 0 or new["from_investments"] > now["from_investments"]:
        out.append("Selling outside an ISA or pension may mean capital gains tax.")
    return out


def lump_sum(plan, state, amount, source):
    """State after paying a lump sum off the mortgage, capped at what is there."""
    held = state.savings if source == "savings" else state.investments
    amount = max(min(amount, held, state.mortgage), 0)
    return amount, State(
        month=state.month, mortgage=state.mortgage - amount, inv_return=state.inv_return, income=state.income,
        savings=state.savings - (amount if source == "savings" else 0),
        investments=state.investments - (amount if source == "investments" else 0))
