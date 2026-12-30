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

from fastapi import FastAPI, File, Request, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from markupsafe import Markup

from . import charts, engine as e, providers, store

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


def this_month():
    return datetime.now(ZoneInfo(os.getenv("TZ") or "Europe/London")).strftime("%Y-%m")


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
    return e.State(c["month"], sav, inv, c["mortgage"], c.get("payment"), c.get("inv_return"))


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
        _, bal = e.build_schedule(plan.debt0, plan.term_months, plan.start, plan)
        return plan.debt0 if gap <= 0 else float(bal[min(gap, plan.term_months) - 1])
    pay, bal = e.forward_schedule(plan, state_of(prev))
    gap = max(e.month_diff(prev["month"], month), 1)
    return max(float(bal[min(gap, len(bal)) - 1]) - prev["done"].get("overpaid", 0), 0)


# ── Analysis, cached because a NAS is slow ───────────────────────────────────

@lru_cache(8)
def original(baseline):
    return e.original_plan(baseline)


@lru_cache(64)
def forward(plan, state, strategy):
    sim = e.outlook(plan, state, strategy)
    return e.summarise(plan, state, sim), e.percentiles(sim, state.month)


@lru_cache(32)
def original_chart(baseline, points, narrow):
    n = max(e.month_diff(baseline.start, points[-1][0]) + 12, 36)
    pct = e.percentiles(original(baseline), baseline.start)
    # A check-in is taken before that month's payment, so it lines up with the previous month's end.
    pct = pct.assign(month=lambda d: d.month + charts.pd.DateOffset(months=1)).head(n)
    return Markup(charts.fan(pct, charts.actuals(points), narrow))


@lru_cache(32)
def forward_chart(plan, state, narrow):
    return Markup(charts.fan(forward(plan, state, plan.strategy)[1], narrow=narrow))


# ── Pages ────────────────────────────────────────────────────────────────────

@app.get("/healthz")
def healthz():
    return {"ok": True}


@app.get("/")
def dashboard(request: Request, lump: str = "", source: str = "savings"):
    plan = store.load_plan()
    if plan is None:
        return RedirectResponse("/plan", 303)
    log = store.checkins()
    if not log:
        return RedirectResponse("/checkin", 303)
    baseline = store.load_plan("baseline") or plan
    c, state = log[-1], state_of(log[-1])
    if state.pot <= 0:
        raise ValueError("The latest check-in has no money in it. Correct it at /checkin.")
    rec = e.recommend(plan, state)
    points = tuple((x["month"], sum(totals(x))) for x in log if e.month_diff(baseline.start, x["month"]) >= 0)
    options = [{"key": s, "rec": e.recommend(plan, state, s), **forward(plan, state, s)[0]} for s in e.STRATEGIES]

    what_if = None
    amount = number({"lump": lump}, "lump", "Lump sum")
    if amount > 0 and source in ("savings", "investments"):
        amount, after = e.lump_sum(plan, state, amount, source)
        if amount > 0 and after.pot > 0:
            what_if = {"amount": amount, "source": source, "before": forward(plan, state, plan.strategy)[0],
                       "after": forward(plan, after, plan.strategy)[0],
                       "pay_before": e.payment_for(state.mortgage, plan.reset_rate, len(e.forward_schedule(plan, state)[0])),
                       "pay_after": e.payment_for(after.mortgage, plan.reset_rate, len(e.forward_schedule(plan, state)[0]))}

    to_fix = e.month_diff(state.month, plan.reset)
    pct = forward(plan, state, plan.strategy)[1]
    return templates.TemplateResponse(request, "dashboard.html", {
        "plan": plan, "c": c, "state": state, "rec": rec, "options": options, "what_if": what_if,
        "lump": lump, "source": source, "to_fix": to_fix, "stale": c["month"] < this_month(),
        "pos": e.position(baseline, original(baseline), state) if points else None,
        "chart_plan": {n: original_chart(baseline, points, n) for n in (False, True)} if points else None,
        "chart_next": {n: forward_chart(plan, state, n) for n in (False, True)},
        "table": pct.iloc[11::12].assign(year=lambda d: d.month.dt.strftime("%b %Y")).to_dict("records"),
        "log": [{**x, "sav": totals(x)[0], "inv": totals(x)[1]} for x in reversed(log)],
    })


@app.post("/done")
async def done(request: Request):
    f = await request.form()
    month = month_value(f, "month", "Month")
    c = next((x for x in store.checkins() if x["month"] == month), None)
    if c is None:
        raise ValueError("That check-in no longer exists.")
    c["done"] = {
        "recorded": True,
        "from_savings": number(f, "from_savings", "From savings"),
        "from_investments": number(f, "from_investments", "From investments"),
        "move_to_investments": number(f, "move_to_investments", "Moved to investments", lo=-1e9),
        "overpaid": number(f, "overpaid", "Overpayment"),
        "overpaid_from": "investments" if f.get("overpaid_from") == "investments" else "savings",
    }
    if min(carried_forward(c)) < -1:
        raise ValueError("Those amounts are more than the savings or investments you had.")
    store.save_checkin(c.pop("month"), c)
    return RedirectResponse("/", 303)


@app.get("/checkin")
def checkin_form(request: Request, month: str = ""):
    plan = store.load_plan()
    if plan is None:
        return RedirectResponse("/plan", 303)
    month = month_value({"m": month or this_month()}, "m", "Month")
    log = store.checkins()
    old = next((x for x in log if x["month"] == month), None)
    prev = next((x for x in reversed(log) if x["month"] < month), None)
    return templates.TemplateResponse(request, "checkin.html", {
        "plan": plan, "month": month, "old": old, "prev": prev, "t212": providers.t212_configured(),
        "mortgage": old["mortgage"] if old else round(expected_mortgage(plan, prev, month), 2),
        "added": old["added"] if old else (plan.contrib_amount if plan.contrib_target == "investments"
                                          and plan.contributes(e.month_diff(plan.start, month)) else 0),
    })


@app.post("/checkin")
async def save_checkin(request: Request):
    plan = store.load_plan()
    if plan is None:
        return RedirectResponse("/plan", 303)
    f = await request.form()
    month = month_value(f, "month", "Month")
    if month < plan.start:
        raise ValueError(f"The plan starts in {nice_month(plan.start)}. Pick that month or later.")
    c = {
        "month": month,
        "accounts": {a: {k: number(f, f"{a}_{k}", f"{label} {k}") for k in ("investments", "savings")}
                     for a, label in providers.ACCOUNTS.items()},
        "mortgage": number(f, "mortgage", "Mortgage balance"),
        "payment": number(f, "payment", "Payment", default=None),
        "added": number(f, "added", "New money added"),
        "inv_return": None, "manual_return": False,
        "note": str(f.get("note", ""))[:500],
    }
    if sum(totals(c)) <= 0:
        raise ValueError("Enter at least one balance.")
    typed = number(f, "inv_return", "Investment return", default=None, lo=-100, hi=1000)
    prev = next((x for x in reversed(store.checkins()) if x["month"] < month), None)
    if typed is not None:
        c["inv_return"], c["manual_return"] = typed / 100, True
    elif prev:
        base = carried_forward(prev)[1]
        if base > 1:
            c["inv_return"] = (totals(c)[1] - c["added"]) / base - 1
    r = e.recommend(plan, state_of(c))
    c["rec"] = r
    c["done"] = {"recorded": False, "from_savings": r["from_savings"], "from_investments": r["from_investments"],
                 "move_to_investments": r["move_to_investments"], "overpaid": 0, "overpaid_from": "savings"}
    if store.load_plan("baseline") is None:
        store.save_plan(plan, "baseline")
    store.save_checkin(c.pop("month"), c)
    return RedirectResponse("/", 303)


@app.post("/delete")
async def delete(request: Request):
    store.delete_checkin(month_value(await request.form(), "month", "Month"))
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
        ("balance", "Balance at the start", "£", "Before any lump sum", 1e8),
        ("term_months", "Term left at the start", "months", "", 480),
        ("current_rate", "Current rate", "%", "", 20),
        ("reset", "First month on the new rate", "month", "The month after your fix ends", None),
        ("reset_rate", "Rate after that", "%", "An estimate until you have an offer", 20),
        ("income_toward_payment", "Paid from income each month", "£", "0 means the pot covers the whole payment, as in the simulator", 1e5)]),
    ("Money", [
        ("start", "Plan start", "month", "First month you paid from the pot", None),
        ("windfall", "Lump sum received", "£", "", 1e8),
        ("initial_payoff", "Paid off the mortgage at the start", "£", "", 1e8),
        ("init_inv_frac", "Share invested at the start", "%", "The rest went to savings", 100),
        ("contrib_amount", "Regular top-up", "£", "", 1e5),
        ("contrib_target", "Top-up goes to", ["investments", "savings"], "", None),
        ("contrib_freq", "Top-up frequency", list(e.FREQ), "", None)]),
    ("Assumptions", [
        ("savings_rate", "Savings rate", "%", "", 20),
        ("savings_tax", "Tax on savings interest", "%", "The simulator assumed 0", 60),
        ("inv_mean", "Expected investment return", "%", "", 30),
        ("inv_vol", "Investment volatility", "%", "", 60)]),
    ("Rule settings", [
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
        "form": PLAN_FORM, "v": values, "first": plan is None, "started": store.load_plan("baseline") is not None})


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
                low = {"term_months": 1, "funding_band": 0.01}.get(name, 0)
                v = number(f, name, label, default=None, lo=low, hi=hi)
                if v is None:
                    raise ValueError(f"{label} is empty.")
                kw[name] = v / 100 if name in PERCENT else v
    kw["term_months"] = int(kw["term_months"])
    if f.get("strategy") not in e.STRATEGIES:
        raise ValueError("Choose a rule to follow.")
    plan = e.Plan(**kw, strategy=f["strategy"])
    if plan.pot0 <= 0 or plan.debt0 <= 0:
        raise ValueError("The lump sum and the mortgage must both be larger than the amount paid off at the start.")
    first = store.checkins()
    if first and first[0]["month"] < plan.start:
        raise ValueError("The plan cannot start after your first check-in.")
    if first and e.month_diff(plan.start, first[-1]["month"]) >= plan.term_months:
        raise ValueError("That term ends before your latest check-in.")
    store.save_plan(plan)
    if f.get("restate"):
        store.save_plan(plan, "baseline")
    return RedirectResponse("/", 303)


@app.get("/export.csv")
def export():
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(["month", *[f"{a}_{k}" for a in providers.ACCOUNTS for k in ("investments", "savings")],
                "mortgage", "investment_return", "recommended_from_investments", "recommended_from_savings",
                "actual_from_investments", "actual_from_savings", "moved_to_investments", "overpaid", "recorded", "note"])
    for c in store.checkins():
        d = c["done"]
        note = c["note"]
        if note[:1] in "=+-@":
            note = "'" + note if note else ""
        w.writerow([c["month"], *[c["accounts"][a][k] for a in providers.ACCOUNTS for k in ("investments", "savings")],
                    c["mortgage"], c["inv_return"], c["rec"]["from_investments"], c["rec"]["from_savings"],
                    d["from_investments"], d["from_savings"], d["move_to_investments"], d["overpaid"], d["recorded"], note])
    return Response(out.getvalue(), media_type="text/csv",
                    headers={"Content-Disposition": "attachment; filename=mortgage-checkins.csv"})
