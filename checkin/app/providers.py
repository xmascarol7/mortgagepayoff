"""Reads balances. Nothing here can place an order or move money."""
import csv
import io
import os
import re

import httpx

ACCOUNTS = {
    "t212_isa": "Trading 212 ISA",
    "t212_invest": "Trading 212 Invest",
    "ajbell": "AJ Bell",
    "savings": "Savings accounts",
}
T212_ENV = {"t212_isa": "TRADING212_ISA", "t212_invest": "TRADING212_INVEST"}


class ProviderError(Exception):
    pass


def t212_configured():
    return [a for a, p in T212_ENV.items() if os.getenv(p + "_KEY") and os.getenv(p + "_SECRET")]


def fetch_t212(account, client=None):
    """Account summary: GET /equity/account/summary, HTTP Basic, one call per 5 seconds."""
    prefix = T212_ENV[account]
    base = os.getenv("TRADING212_URL", "https://live.trading212.com/api/v0")
    client = client or httpx.Client(timeout=20)
    try:
        r = client.get(f"{base}/equity/account/summary",
                       auth=(os.environ[prefix + "_KEY"], os.environ[prefix + "_SECRET"]))
    except httpx.HTTPError as ex:
        raise ProviderError(f"Could not reach Trading 212 ({type(ex).__name__}).") from ex
    if r.status_code != 200:
        raise ProviderError({
            401: "Trading 212 rejected the key. Check the key and secret in .env.",
            403: "The Trading 212 key lacks the account data permission.",
            429: "Trading 212 allows one request every 5 seconds. Try again shortly.",
        }.get(r.status_code, f"Trading 212 returned an error ({r.status_code})."))
    try:
        d = r.json()
        if d["currency"] != "GBP":
            raise ProviderError(f"This Trading 212 account reports in {d['currency']}, not GBP. Enter it by hand.")
        cash = d["cash"]
        return {"investments": round(float(d["investments"]["currentValue"]), 2),
                "savings": round(sum(float(cash.get(k) or 0)
                                     for k in ("availableToTrade", "inPies", "reservedForOrders")), 2)}
    except (KeyError, TypeError, ValueError) as ex:
        raise ProviderError("Trading 212 sent an answer this app does not recognise.") from ex


def _number(text):
    t = re.sub(r"[£,\s]", "", text or "")
    neg = t.startswith("(") and t.endswith(")")
    try:
        v = float(t.strip("()"))
    except ValueError:
        return None
    return -v if neg else v


def parse_ajbell(raw):
    """Add up the value column of a portfolio CSV. Cash rows count as savings."""
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252", errors="replace")
    rows = [[c.strip() for c in r] for r in csv.reader(io.StringIO(text)) if any(c.strip() for c in r)]
    wanted = re.compile(r"^(market |current |total )?value\s*(\(?(£|gbp)\)?)?$", re.I)
    for i, row in enumerate(rows):
        cols = [j for j, c in enumerate(row) if wanted.match(c)]
        if cols:
            break
    else:
        raise ProviderError("No column called Value was found. Export the portfolio page, not the transaction "
                            "history, or type the totals in.")
    out, used = {"investments": 0.0, "savings": 0.0}, 0
    for r in rows[i + 1:]:
        v = _number(r[cols[0]]) if len(r) > cols[0] else None
        name = next((c for c in r if c), "")
        if v is None or re.match(r"(grand |sub ?)?totals?\b", name, re.I) or name == r[cols[0]]:
            continue
        out["savings" if re.match(r"(available |gbp )?cash\b", name, re.I) else "investments"] += v
        used += 1
    if not used:
        raise ProviderError("The file has a Value column but no holdings under it.")
    return {k: round(v, 2) for k, v in out.items()} | {"rows": used}
