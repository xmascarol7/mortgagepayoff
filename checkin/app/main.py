import base64
import csv
import io
import os
import secrets
from dataclasses import fields, replace
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Request, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.concurrency import run_in_threadpool
from markupsafe import Markup

from . import charts, engine as e, lock, providers, store

HERE = Path(__file__).parent
app = FastAPI(title="Mortgage plan check-in", docs_url=None, redoc_url=None, openapi_url=None)
app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
templates = Jinja2Templates(HERE / "templates")


def gbp(v):
    return f"{'-' if round(v) < 0 else ''}£{abs(round(v)):,}"


def nice_month(ym):
    return datetime.strptime(ym, "%Y-%m").strftime("%B %Y")


templates.env.filters.update(gbp=gbp, pct=lambda v: f"{v:.0%}", nice=nice_month)
templates.env.globals.update(STRATEGIES=e.STRATEGIES, ACCOUNTS=providers.ACCOUNTS)


def now():
    return datetime.now(ZoneInfo(os.getenv("TZ") or "Europe/London"))


def this_month():
    return now().strftime("%Y-%m")


@app.middleware("http")
async def guard(request: Request, call_next):
    """Optional password, and no form posts from other sites."""
    password = os.getenv("APP_PASSWORD")
    if password and request.url.path != "/healthz":
        try:
            given = base64.b64decode(request.headers.get("authorization", "").removeprefix("Basic ")).split(b":", 1)[1]
        except (ValueError, IndexError):
            given = b""
        if not secrets.compare_digest(given, password.encode()):
            return PlainTextResponse("Password needed", 401, {"WWW-Authenticate": 'Basic realm="Check-in"'})
    if request.method == "POST":
        origin = request.headers.get("origin")
        if origin and urlsplit(origin).netloc != request.headers.get("host"):
            return PlainTextResponse("Cross-site request refused", 403)
    return await call_next(request)


@app.exception_handler(ValueError)
async def bad_value(request, ex):
    return templates.TemplateResponse(request, "error.html", {"message": str(ex)}, status_code=400)


def number(form, key, label, default=0.0, lo=0.0, hi=1e9):
    raw = str(form.get(key, "")).replace(",", "").replace("£", "").replace("%", "").strip()
    if raw == "":
        return default
    try:
        v = float(raw)
    except ValueError:
        raise ValueError(f"{label}: '{raw}' is not a number.") from None
    if not lo <= v <= hi:
        raise ValueError(f"{label} must be between {lo:g} and {hi:g}.")
    return v


def month_value(form, key, label):
    raw = str(form.get(key, ""))
    try:
        return datetime.strptime(raw, "%Y-%m").strftime("%Y-%m")
    except ValueError:
        raise ValueError(f"{label} must be a month such as 2027-07.") from None


# ── Records ──────────────────────────────────────────────────────────────────

def totals(c):
    return (sum(a["savings"] for a in c["accounts"].values()),
            sum(a["investments"] for a in c["accounts"].values()))


def state_of(c):
    sav, inv = totals(c)
    return e.State(c["month"], sav, inv, c["mortgage"], c.get("payment"), c.get("inv_return"), income_planned(c))


def income_planned(c):
    """Income put towards the payment. Check-ins from before this could be entered used the plan's amount."""
    return c["income"] if c.get("income") is not None else c["rec"]["gross_payment"] - c["rec"]["due"]


def extra_income(held, log):
    """For each check-in, income paid in before it beyond what the locked paths assumed."""
    usual = held["plan"].get("income_toward_payment", 0)
    out, total = [], 0.0
    for c in log:
        out.append(round(total, 2))
        first = held.get("income0") if c["month"] == held["month"] else None
        gross = c["rec"]["gross_payment"]
        paid = c["done"].get("income", income_planned(c))
        total += min(paid, gross) - min(usual if first is None else first, gross)
    return tuple(out)


def carried_forward(c):
    """What was left just after a month's actions."""
    d = c["done"]
    sav, inv = totals(c)
    over = d.get("overpaid", 0)
    from_sav = d.get("overpaid_from") == "savings"
    return (sav - d["from_savings"] - d["move_to_investments"] - (over if from_sav else 0),
            inv - d["from_investments"] + d["move_to_investments"] - (0 if from_sav else over))


def expected_mortgage(plan, prev, month):
    if prev is None:
        gap = e.month_diff(plan.start, month)
        _, bal = e.build_schedule(plan.balance, plan.term_months, plan.start, plan)
        return plan.balance if gap <= 0 else float(bal[min(gap, plan.term_months) - 1])
    pay, bal = e.forward_schedule(plan, state_of(prev))
    gap = max(e.month_diff(prev["month"], month), 1)
    return max(float(bal[min(gap, len(bal)) - 1]) - prev["done"].get("overpaid", 0), 0)


def market_return(prev, c):
    """How investments did since the previous check-in, after money in and out."""
    base = carried_forward(prev)[1]
    return (totals(c)[1] - c["added"]) / base - 1 if base > 1 else None


def refresh_next(plan, month):
    """The check-in after an edited one measures its return from it, so work that out again."""
    log = store.checkins()
    i = next((i for i, x in enumerate(log) if x["month"] > month), None)
    if i and not log[i]["manual_return"]:
        c = log[i]
        c["inv_return"] = market_return(log[i - 1], c)
        follow(plan, c)
        store.save_checkin(c.pop("month"), c)


# ── Analysis, cached because a NAS is slow ───────────────────────────────────

@lru_cache(64)
def forward(plan, state, strategy):
    return e.summarise(plan, state, e.outlook(plan, state, strategy))


@lru_cache(12)
def locked_view(lock_id, lock_month, plan, strategy, states, extra):
    """Everything the page says about the locked paths, for one rule and one set of check-ins."""
    pots, failed, bal = lock.paths(lock_id, strategy)
    alive, history = e.track_paths(plan, lock_month, pots, bal, states, extra)
    fix = e.month_diff(lock_month, plan.reset)
    clear = np.asarray(pots[fix - 1]) >= bal[fix - 1] if 1 <= fix <= len(bal) else None
    # Paths are in random order, so the first few of each kind are a fair sample. More lines than this
    # turn into a solid block that hides the dead ones.
    shown_dead, shown_alive = np.flatnonzero(~alive)[:150], np.flatnonzero(alive)[:120]
    start = np.full((1, 1), states[0].pot) if states[0].month == lock_month else None
    pick = np.concatenate([shown_dead, shown_alive])
    n_alive = int(alive.sum())
    lines, bands = np.empty((len(bal), len(pick)), np.float32), np.full((len(bal), 3), np.nan)
    for m in range(len(bal)):
        row = np.asarray(pots[m])
        lines[m] = row[pick]
        if n_alive:
            bands[m] = np.percentile(row[alive], [10, 50, 90])
    first = float(start[0, 0]) if start is not None else float(lines[0].mean())
    lines = np.vstack([np.full((1, len(pick)), first, np.float32), lines])
    table = (
        pd.DataFrame(bands, columns=["p10", "p50", "p90"])
        .assign(mortgage=bal, month=pd.period_range(lock_month, periods=len(bal), freq="M"))
        .iloc[11::12]
        .assign(month=lambda d: d.month.dt.strftime("%b %Y"))
    )
    return {
        "alive": n_alive, "total": len(alive), "history": history,
        "lasts": float(1 - failed[alive].mean()) if n_alive else None, "lasts_all": float(1 - failed.mean()),
        "clears": float(clear[alive].mean()) if clear is not None and n_alive else None,
        "table": table.to_dict("records") if n_alive else [],
        "dead_lines": lines[:, :len(shown_dead)], "alive_lines": lines[:, len(shown_dead):],
        "middle": np.r_[first, bands[:, 1]] if n_alive else None,
    }


@lru_cache(32)
def locked_chart(lock_id, lock_month, start_mortgage, plan, strategy, states, extra, months, narrow):
    v = locked_view(lock_id, lock_month, plan, strategy, states, extra)
    bal = np.r_[start_mortgage, lock.paths(lock_id, strategy)[2]]
    points = pd.DataFrame([(lock_month, states[0].pot)] + [(h["month"], h["actual"]) for h in v["history"]],
                          columns=["month", "pot"]).assign(month=lambda d: pd.to_datetime(d.month))
    end = min(months, len(bal))
    return Markup(charts.paths(lock_month, v["dead_lines"][:end], v["alive_lines"][:end],
                               None if v["middle"] is None else v["middle"][:end], bal[:end], points, narrow))


# ── Pages ────────────────────────────────────────────────────────────────────

@app.get("/healthz")
def healthz():
    return {"ok": True}


@app.get("/")
def home(request: Request, month: str = "", lump: str = "", source: str = "savings", show: str = "",
         span: str = "near", edit: str = ""):
    """The whole monthly routine: last month, this month's balances, the paths, where to withdraw from."""
    plan = store.load_plan()
    if plan is None:
        return RedirectResponse("/plan", 303)
    log = store.checkins()
    latest = log[-1] if log else None
    # Stay on a month until what was done is recorded, then move on once the calendar has.
    default = latest["month"] if latest and (latest["month"] >= this_month() or not latest["done"]["recorded"]) \
        else max(this_month(), plan.start)
    month = month_value({"m": month or default}, "m", "Month")
    old = next((x for x in log if x["month"] == month), None)
    prev = next((x for x in reversed(log) if x["month"] < month), None)
    page = {
        "plan": plan, "month": month, "old": old, "prev": prev, "edit": bool(edit), "is_latest": old is not None and old is latest,
        "t212": providers.t212_configured(), "this_month": this_month(), "home_month": default,
        "following": e.add_months(month, 1),
        "mortgage": old["mortgage"] if old else round(expected_mortgage(plan, prev, month), 2),
        "income": income_planned(old) if old else plan.income_toward_payment,
        "added": old["added"] if old else (plan.contrib_amount if plan.contrib_target == "investments"
                                          and plan.contributes(e.month_diff(plan.start, month)) else 0),
        "left": carried_forward(prev) if prev else None,
        "log": [{**x, "sav": totals(x)[0], "inv": totals(x)[1]} for x in reversed(log)],
    }
    if latest:
        page |= results(plan, log, lump, source, show if show in e.STRATEGIES else plan.strategy, span)
    return templates.TemplateResponse(request, "home.html", page)


def results(plan, log, lump, source, show, span):
    """Everything worked out from the latest check-in."""
    c, state = log[-1], state_of(log[-1])
    held = store.load_lock()
    if held is None:
        lock.create(plan, state, now())
        held = store.load_lock()
    since = [x for x in log if x["month"] >= held["month"]]
    states = tuple(state_of(x) for x in since)
    extra = extra_income(held, since)
    months = 10_000 if span == "full" else max(e.month_diff(held["month"], state.month) + 13, 37)

    def view(strategy):
        # Matching ignores the approach being followed, so the cache is shared between them
        args = (held["id"], held["month"], replace(plan, strategy="bucket"), strategy, states, extra)
        return locked_view(*args), {n: locked_chart(held["id"], held["month"], states[0].mortgage, *args[2:], months, n)
                                    for n in (False, True)}

    what_if = None
    amount = number({"lump": lump}, "lump", "Lump sum")
    if amount > 0 and source in ("savings", "investments"):
        amount, after = e.lump_sum(plan, state, amount, source)
        if amount > 0 and after.pot > 0:
            left = len(e.forward_schedule(plan, state)[0])
            what_if = {"amount": amount, "source": source, "before": forward(plan, state, plan.strategy),
                       "after": forward(plan, after, plan.strategy),
                       "pay_before": e.payment_for(state.mortgage, plan.reset_rate, left),
                       "pay_after": e.payment_for(after.mortgage, plan.reset_rate, left)}
    locked, chart = view(plan.strategy)
    other = view(show) if show != plan.strategy else None
    return {
        "c": c, "state": state, "rec": e.recommend(plan, state), "held": held, "locked": locked, "chart": chart,
        "last": locked["history"][-1] if locked["history"] else None, "span": span, "show": show,
        "other": other and {"locked": other[0], "chart": other[1]},
        "needs": e.switch_needs(plan, state, show) if other else None,
        "options": [{"key": s, "rec": e.recommend(plan, state, s), **forward(plan, state, s)} for s in e.STRATEGIES],
        "lock_income": held["plan"].get("income_toward_payment", 0), "taken": income_planned(c),
        "to_fix": e.month_diff(state.month, plan.reset), "what_if": what_if, "lump": lump, "source": source,
    }


@app.post("/done")
async def done(request: Request):
    f = await request.form()
    month = month_value(f, "month", "Month")
    c = next((x for x in store.checkins() if x["month"] == month), None)
    if c is None:
        raise ValueError("That check-in no longer exists.")
    c["done"] = {
        "recorded": True,
        "income": number(f, "income", "From your income", default=income_planned(c)),
        "from_savings": number(f, "from_savings", "From savings"),
        "from_investments": number(f, "from_investments", "From investments"),
        "move_to_investments": number(f, "move_to_investments", "Moved to investments", lo=-1e9),
        "overpaid": number(f, "overpaid", "Overpayment"),
        "overpaid_from": "investments" if f.get("overpaid_from") == "investments" else "savings",
    }
    if min(carried_forward(c)) < -1:
        raise ValueError("Those amounts are more than the savings or investments you had.")
    store.save_checkin(c.pop("month"), c)
    refresh_next(store.load_plan(), month)
    return RedirectResponse(f"/?month={month}#withdraw", 303)


def follow(plan, c):
    """Set the recommendation, and assume it was followed unless something was recorded."""
    c["rec"] = r = e.recommend(plan, state_of(c))
    if not c.get("done", {}).get("recorded"):
        c["done"] = {"recorded": False, "income": income_planned(c), "from_savings": r["from_savings"],
                     "from_investments": r["from_investments"], "move_to_investments": r["move_to_investments"],
                     "overpaid": 0, "overpaid_from": "savings"}


@app.get("/checkin")
def old_checkin_page():
    return RedirectResponse("/", 303)


@app.post("/checkin")
async def save_checkin(request: Request):
    plan = store.load_plan()
    if plan is None:
        return RedirectResponse("/plan", 303)
    f = await request.form()
    month = month_value(f, "month", "Month")
    if month < plan.start:
        raise ValueError(f"The plan starts in {nice_month(plan.start)}. Pick that month or later.")
    log = store.checkins()
    old = next((x for x in log if x["month"] == month), None)
    prev = next((x for x in reversed(log) if x["month"] < month), None)
    before = old or prev
    for a, label in providers.ACCOUNTS.items():
        for k, name in (("investments", "invested"), ("savings", "cash")):
            if before and before["accounts"][a][k] > 0 and not str(f.get(f"{a}_{k}", "")).strip():
                raise ValueError(f"{label}, {name} is blank, but it was {gbp(before['accounts'][a][k])} last time. "
                                 "Enter 0 if there is nothing left in it.")
    c = {
        "month": month,
        "accounts": {a: {k: number(f, f"{a}_{k}", f"{label} {k}") for k in ("investments", "savings")}
                     for a, label in providers.ACCOUNTS.items()},
        "mortgage": number(f, "mortgage", "Mortgage balance"),
        "payment": number(f, "payment", "Payment", default=None),
        "added": number(f, "added", "New money added"),
        "income": number(f, "income", "From your income", default=plan.income_toward_payment),
        "inv_return": None, "manual_return": False,
        "note": str(f.get("note", ""))[:500],
    }
    if sum(totals(c)) <= 0:
        raise ValueError("Enter at least one balance.")
    typed = number(f, "inv_return", "Investment return", default=None, lo=-100, hi=1000)
    if typed is not None:
        c["inv_return"], c["manual_return"] = typed / 100, True
    elif prev:
        c["inv_return"] = market_return(prev, c)
    if old and old["done"]["recorded"]:
        c["done"] = {"income": income_planned(old), **old["done"]}
        if min(carried_forward(c)) < -1:
            raise ValueError("Those balances are smaller than what you recorded taking out this month.")
    follow(plan, c)
    store.save_checkin(c.pop("month"), c)
    refresh_next(plan, month)
    await run_in_threadpool(refresh_lock)
    return RedirectResponse(f"/?month={month}#paths", 303)


def refresh_lock(force=False):
    """Lock at the first check-in. Until there is a second one, corrections lock again; after that
    only an explicit request does, so the goalposts stay put."""
    log, held = store.checkins(), store.load_lock()
    if not log:
        lock.remove()
    elif force or held is None or len(log) == 1 or held["month"] < log[0]["month"]:
        c = log[-1] if force else log[0]
        lock.create(store.load_plan(), state_of(c), now())


@app.post("/approach")
async def approach(request: Request):
    f, plan = await request.form(), store.load_plan()
    if plan is None or f.get("strategy") not in e.STRATEGIES:
        raise ValueError("Choose an approach.")
    plan = replace(plan, strategy=f["strategy"])
    store.save_plan(plan)
    log = store.checkins()
    if log and not log[-1]["done"]["recorded"]:
        c = log[-1]
        follow(plan, c)
        store.save_checkin(c.pop("month"), c)
    return RedirectResponse("/", 303)


@app.post("/delete")
async def delete(request: Request):
    store.delete_checkin(month_value(await request.form(), "month", "Month"))
    await run_in_threadpool(refresh_lock)
    return RedirectResponse("/", 303)


@app.post("/fetch/{account}")
def fetch(account: str):
    if account not in providers.t212_configured():
        return JSONResponse({"error": "No key is set for this account."}, 400)
    try:
        return providers.fetch_t212(account)
    except providers.ProviderError as ex:
        return JSONResponse({"error": str(ex)}, 502)


@app.post("/import/ajbell")
async def import_ajbell(file: UploadFile = File(...)):
    try:
        return providers.parse_ajbell(await file.read(2_000_000))
    except providers.ProviderError as ex:
        return JSONResponse({"error": str(ex)}, 400)


# (field, label, unit, help, max)
PLAN_FORM = [
    ("Mortgage", [
        ("start", "Plan start", "month", "First month you pay from the pot", None),
        ("balance", "Balance at the start", "£", "", 1e8),
        ("term_months", "Term left at the start", "months", "", 480),
        ("current_rate", "Current rate", "%", "", 20),
        ("reset", "First month on the new rate", "month", "The month after your fix ends", None),
        ("reset_rate", "Rate after that", "%", "An estimate until you have an offer", 20),
        ("income_toward_payment", "From your income in a typical month", "£", "Used for future months. You enter the real amount each month", 1e5)]),
    ("Top-ups", [
        ("contrib_amount", "Regular top-up", "£", "", 1e5),
        ("contrib_target", "Top-up goes to", ["investments", "savings"], "", None),
        ("contrib_freq", "Top-up frequency", list(e.FREQ), "", None)]),
    ("Assumptions", [
        ("savings_rate", "Savings rate", "%", "", 20),
        ("savings_tax", "Tax on savings interest", "%", "The simulator assumed 0", 60),
        ("inv_mean", "Expected investment return", "%", "", 30),
        ("inv_vol", "Investment volatility", "%", "", 60)]),
    ("Approach settings", [
        ("tolerance", "Path tolerance in month one", "%", "A locked path further than this from your real pot is dead. It widens over time, up to three times this", 25),
        ("funding_target", "Funding ratio: target", "x", "", 3),
        ("funding_band", "Funding ratio: band", "x", "", 1),
        ("mix_target", "Constant mix: share invested", "%", "", 95),
        ("bucket_months", "Bucket: cash floor", "payments", "", 60)]),
]
PERCENT = {n for _, fs in PLAN_FORM for n, _, unit, _, _ in fs if unit == "%"}


@app.get("/plan")
def plan_form(request: Request):
    plan = store.load_plan()
    shown = plan or replace(e.Plan(), start=this_month())
    values = {f.name: getattr(shown, f.name) for f in fields(e.Plan)}
    values |= {k: round(values[k] * 100, 6) for k in PERCENT}
    values = {k: f"{v:g}" if isinstance(v, float) and abs(v) < 1e5 else (int(v) if isinstance(v, float) and v == int(v) else v)
              for k, v in values.items()}
    return templates.TemplateResponse(request, "plan.html", {
        "form": PLAN_FORM, "v": values, "first": plan is None, "held": store.load_lock()})


@app.post("/plan")
async def save_plan(request: Request):
    f = await request.form()
    kw = {}
    for _, group in PLAN_FORM:
        for name, label, unit, _, hi in group:
            if unit == "month":
                kw[name] = month_value(f, name, label)
            elif isinstance(unit, list):
                if f.get(name) not in unit:
                    raise ValueError(f"Choose a value for {label}.")
                kw[name] = f[name]
            else:
                low = {"term_months": 1, "funding_band": 0.01, "tolerance": 0.5, "balance": 1}.get(name, 0)
                v = number(f, name, label, default=None, lo=low, hi=hi)
                if v is None:
                    raise ValueError(f"{label} is empty.")
                kw[name] = v / 100 if name in PERCENT else v
    kw["term_months"] = int(kw["term_months"])
    if f.get("strategy") not in e.STRATEGIES:
        raise ValueError("Choose an approach.")
    plan = e.Plan(**kw, strategy=f["strategy"])
    first = store.checkins()
    if first and first[0]["month"] < plan.start:
        raise ValueError("The plan cannot start after your first check-in.")
    if first and e.month_diff(plan.start, first[-1]["month"]) >= plan.term_months:
        raise ValueError("That term ends before your latest check-in.")
    old = store.load_plan()
    store.save_plan(plan)
    if first:
        c = first[-1]
        if not c["done"]["recorded"]:
            # An untouched month follows the new typical income; an amount set for that month stays
            if old and abs(income_planned(c) - old.income_toward_payment) < 0.01:
                c["income"] = plan.income_toward_payment
            follow(plan, c)
            store.save_checkin(c.pop("month"), c)
        await run_in_threadpool(refresh_lock, bool(f.get("relock")))
    return RedirectResponse("/", 303)


@app.get("/export.csv")
def export():
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(["month", *[f"{a}_{k}" for a in providers.ACCOUNTS for k in ("investments", "savings")],
                "mortgage", "investment_return", "recommended_from_investments", "recommended_from_savings",
                "actual_from_investments", "actual_from_savings", "moved_to_investments", "overpaid", "recorded", "note",
                "income_planned", "income_actual"])
    for c in store.checkins():
        d = c["done"]
        note = c["note"]
        if note[:1] in "=+-@":
            note = "'" + note if note else ""
        w.writerow([c["month"], *[c["accounts"][a][k] for a in providers.ACCOUNTS for k in ("investments", "savings")],
                    c["mortgage"], c["inv_return"], c["rec"]["from_investments"], c["rec"]["from_savings"],
                    d["from_investments"], d["from_savings"], d["move_to_investments"], d["overpaid"], d["recorded"], note,
                    income_planned(c), d.get("income", income_planned(c))])
    return Response(out.getvalue(), media_type="text/csv",
                    headers={"Content-Disposition": "attachment; filename=mortgage-checkins.csv"})
