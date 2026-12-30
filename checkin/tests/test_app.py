import httpx
import pytest
from fastapi.testclient import TestClient

from app import engine as e, main, providers, store


@pytest.fixture
def web(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.delenv("APP_PASSWORD", raising=False)
    monkeypatch.setattr(main, "this_month", lambda: "2026-05")
    monkeypatch.setattr(e, "N_LOCKED", 3000)
    monkeypatch.setattr(e, "N_SIMS", 500)
    return TestClient(main.app)


def plan_data(**k):
    d = {n: getattr(e.Plan(), n) for _, g in main.PLAN_FORM for n, *_ in g}
    return {**d, **{n: d[n] * 100 for n in main.PERCENT}, "strategy": "bucket", **k}


def check(month, inv, sav, **k):
    return {"month": month, "ajbell_investments": inv, "savings_savings": sav, "mortgage": 497500, "added": 0, **k}


def test_full_cycle(web):
    assert web.get("/").url.path == "/plan"
    assert "first month" in web.post("/plan", data=plan_data()).text
    assert store.load_plan() == e.Plan(strategy="bucket")
    assert "Withdraw £" in web.post("/checkin", data=check("2026-04", "350,000", "£150,000")).text
    web.post("/done", data={"month": "2026-04", "from_investments": 1000, "from_savings": 1108,
                            "move_to_investments": 0, "overpaid": 5000, "overpaid_from": "investments"})
    # 350,000 - 1,000 - 5,000 = 344,000; now 340,660 including 100 of new money is a 1% fall
    web.post("/checkin", data=check("2026-05", 340660, 148892, added=100))
    c = store.checkins()[-1]
    assert c["inv_return"] == pytest.approx(-0.01)
    assert c["rec"]["from_investments"] == pytest.approx(0.05 * c["rec"]["due"])
    page = web.get("/?lump=20000&source=savings").text
    assert page.count("<svg") == 2 and "paths are still alive" in page and "After paying £20,000" in page
    assert web.get("/export.csv").text.count("\n") == 3


def test_lock_moves_only_until_the_second_checkin(web):
    web.post("/plan", data=plan_data())
    web.post("/checkin", data=check("2026-04", 350000, 150000))
    first = store.load_lock()["id"]
    web.post("/checkin", data=check("2026-04", 360000, 150000))
    second = store.load_lock()
    assert second["id"] != first and second["pot"] == 510000
    web.post("/checkin", data=check("2026-05", 361000, 149000))
    web.post("/plan", data=plan_data(inv_mean=4))
    assert store.load_lock() == second
    web.post("/plan", data=plan_data(relock="1"))
    assert store.load_lock()["month"] == "2026-05"
    assert len(list((main.lock._dir("x").parent).iterdir())) == 1


def test_compare_and_switch(web):
    web.post("/plan", data=plan_data())
    web.post("/checkin", data=check("2026-04", 350000, 150000))
    page = web.get("/?show=constant_mix&span=full").text
    assert "Changing to constant mix" in page and page.count("<svg") == 4
    held = store.load_lock()
    web.post("/approach", data={"strategy": "constant_mix"})
    c = store.checkins()[-1]
    assert store.load_plan().strategy == "constant_mix" and c["rec"]["strategy"] == "constant_mix"
    assert c["done"]["from_investments"] == c["rec"]["from_investments"] and store.load_lock() == held


def test_income_is_set_each_month(web):
    web.post("/plan", data=plan_data())
    page = web.post("/checkin", data=check("2026-04", 350000, 150000, income="1,500")).text
    assert "£1,500 of the" in page
    held, c = store.load_lock(), store.checkins()[-1]
    gross = c["rec"]["gross_payment"]
    assert c["rec"]["from_investments"] + c["rec"]["from_savings"] == pytest.approx(gross - 1500)
    web.post("/checkin", data=check("2026-05", 350000, 150000, income=700))
    web.post("/done", data={"month": "2026-05", "income": 900, "from_investments": 700, "from_savings": 500})
    # the lock assumed 1,500 in April and nothing after that
    web.post("/checkin", data=check("2026-06", 350000, 150000, income=0))
    assert main.extra_income(held, store.checkins()) == (0, 0, 900)
    assert store.load_lock() == held
    assert web.get("/export.csv").text.splitlines()[0].endswith("income_planned,income_actual")


def test_page_stays_on_a_month_until_it_is_done(web, monkeypatch):
    web.post("/plan", data=plan_data())
    web.post("/checkin", data=check("2026-04", 350000, 150000))
    page = web.get("/").text  # the clock says May, but April is not recorded
    assert "April 2026</h1>" in page and "isn&#39;t finished" in page.replace("isn't", "isn&#39;t") and "I've done this" in page
    c = store.checkins()[-1]
    web.post("/done", data={"month": "2026-04", **{k: c["rec"][k] for k in ("from_investments", "from_savings")}})
    page = web.get("/").text
    assert "May 2026</h1>" in page and "Pot after April 2026" in page and 'id="withdraw"' not in page
    page = web.post("/checkin", data=check("2026-05", 350000, 150000)).text
    assert "May 2026</h1>" in page and 'id="withdraw"' in page
    assert web.get("/checkin").url.path == "/"


def test_blank_balance_is_not_zero(web):
    web.post("/plan", data=plan_data())
    web.post("/checkin", data=check("2026-04", 350000, 150000))
    r = web.post("/checkin", data=check("2026-05", "", 150000))
    assert r.status_code == 400 and "AJ Bell, invested is blank" in r.text
    assert web.post("/checkin", data=check("2026-05", 0, 150000)).status_code == 200


def test_correcting_a_month_keeps_the_record_and_updates_the_next(web):
    web.post("/plan", data=plan_data())
    web.post("/checkin", data=check("2026-04", 350000, 150000))
    web.post("/done", data={"month": "2026-04", "from_investments": 1000, "from_savings": 1000})
    web.post("/checkin", data=check("2026-05", 349000, 149000))
    assert store.checkins()[1]["inv_return"] == pytest.approx(0)
    assert "Back to May 2026" in web.get("/?month=2026-04").text
    web.post("/checkin", data=check("2026-04", 340000, 150000))
    first, second = store.checkins()
    assert first["done"]["recorded"] and first["done"]["from_investments"] == 1000
    assert second["inv_return"] == pytest.approx(349000 / 339000 - 1)


def test_new_typical_income_reaches_an_open_checkin(web):
    web.post("/plan", data=plan_data())
    web.post("/checkin", data=check("2026-04", 350000, 150000))
    first = store.load_lock()
    web.post("/plan", data=plan_data(income_toward_payment=1000))
    c, held = store.checkins()[-1], store.load_lock()
    assert c["income"] == 1000 and c["rec"]["due"] == pytest.approx(c["rec"]["gross_payment"] - 1000)
    assert held["id"] != first["id"] and held["pot"] == 500000 and held["plan"]["income_toward_payment"] == 1000
    web.post("/checkin", data=check("2026-04", 350000, 150000, income=1200))
    web.post("/plan", data=plan_data(income_toward_payment=800))
    assert store.checkins()[-1]["income"] == 1200


def test_income_can_cover_everything(web):
    web.post("/plan", data=plan_data(strategy="constant_mix"))
    page = web.post("/checkin", data=check("2026-04", 450000, 50000, income=5000)).text
    assert "Nothing to withdraw" in page and "move from investments to savings" in page and "unused" in page


def test_bad_input_is_refused(web):
    web.post("/plan", data=plan_data())
    assert web.post("/checkin", data=check("2026-04", "lots", 1)).status_code == 400
    assert web.post("/checkin", data=check("2026-04", "nan", 1)).status_code == 400
    assert web.post("/checkin", data=check("2020-01", 1, 1)).status_code == 400
    assert web.post("/plan", data=plan_data(), headers={"origin": "http://evil.example"}).status_code == 403


def test_expected_mortgage_allows_for_overpayment(web):
    web.post("/plan", data=plan_data())
    web.post("/checkin", data=check("2026-04", 350000, 150000))
    before = main.expected_mortgage(store.load_plan(), store.checkins()[-1], "2026-05")
    web.post("/done", data={"month": "2026-04", "overpaid": 5000})
    assert main.expected_mortgage(store.load_plan(), store.checkins()[-1], "2026-05") == pytest.approx(before - 5000)


def test_password(web, monkeypatch):
    monkeypatch.setenv("APP_PASSWORD", "s3cret")
    assert web.get("/plan").status_code == 401
    assert web.get("/plan", auth=("x", "wrong")).status_code == 401
    assert web.get("/plan", auth=("x", "s3cret")).status_code == 200
    assert web.get("/healthz").status_code == 200


SUMMARY = {"id": 1, "currency": "GBP", "totalValue": 1300.5, "investments": {"currentValue": 1000.5},
           "cash": {"availableToTrade": 250, "inPies": 30, "reservedForOrders": 20}}


def t212(monkeypatch, status=200, body=SUMMARY):
    monkeypatch.setenv("TRADING212_ISA_KEY", "k")
    monkeypatch.setenv("TRADING212_ISA_SECRET", "s")
    seen = []
    client = httpx.Client(transport=httpx.MockTransport(lambda r: seen.append(r) or httpx.Response(status, json=body)))
    return client, seen


def test_t212(monkeypatch):
    client, seen = t212(monkeypatch)
    assert providers.fetch_t212("t212_isa", client) == {"investments": 1000.5, "savings": 300}
    assert (seen[0].method, seen[0].url.path) == ("GET", "/api/v0/equity/account/summary")
    assert seen[0].headers["authorization"] == "Basic azpz"


@pytest.mark.parametrize("status,body,words", [(401, {}, "rejected"), (403, {}, "permission"), (200, {"x": 1}, "recognise"),
                                               (200, SUMMARY | {"currency": "USD"}, "USD")])
def test_t212_errors(monkeypatch, status, body, words):
    with pytest.raises(providers.ProviderError, match=words):
        providers.fetch_t212("t212_isa", t212(monkeypatch, status, body)[0])


def test_ajbell_csv():
    raw = 'Portfolio\n\nInvestment,Quantity,Price,Value (£)\n"Fund A",10,1.00,"1,234.50"\nFund B,5,2,£100\nCash GBP,,,50.25\nTotal,,,"1,384.75"\n'
    assert providers.parse_ajbell(raw.encode("cp1252")) == {"investments": 1334.5, "savings": 50.25, "rows": 3}
    with pytest.raises(providers.ProviderError):
        providers.parse_ajbell(b"Date,Trade\n1,2\n")
