"""One SQLite file holding the plan and one record per month."""
import json
import os
import sqlite3
from contextlib import closing
from dataclasses import asdict, fields
from pathlib import Path

from .engine import Plan


def _db():
    path = Path(os.getenv("DATA_DIR", "/data")) / "checkin.db"
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE IF NOT EXISTS plan (name TEXT PRIMARY KEY, data TEXT NOT NULL)")
    con.execute("CREATE TABLE IF NOT EXISTS checkins (month TEXT PRIMARY KEY, data TEXT NOT NULL)")
    return con


def load_plan():
    with closing(_db()) as con:
        row = con.execute("SELECT data FROM plan WHERE name='current'").fetchone()
    if not row:
        return None
    known = {f.name for f in fields(Plan)}  # ignore settings that older versions had
    return Plan(**{k: v for k, v in json.loads(row[0]).items() if k in known})


def save_plan(plan):
    with closing(_db()) as con, con:
        con.execute("INSERT OR REPLACE INTO plan VALUES ('current',?)", (json.dumps(asdict(plan)),))


def load_lock():
    with closing(_db()) as con:
        row = con.execute("SELECT data FROM plan WHERE name='lock'").fetchone()
    return json.loads(row[0]) if row else None


def save_lock(lock):
    with closing(_db()) as con, con:
        con.execute("DELETE FROM plan WHERE name='lock'")
        if lock:
            con.execute("INSERT INTO plan VALUES ('lock',?)", (json.dumps(lock),))


def checkins():
    """All check-ins, oldest first."""
    with closing(_db()) as con:
        rows = con.execute("SELECT month, data FROM checkins ORDER BY month").fetchall()
    return [{"month": m, **json.loads(d)} for m, d in rows]


def save_checkin(month, data):
    with closing(_db()) as con, con:
        con.execute("INSERT OR REPLACE INTO checkins VALUES (?,?)", (month, json.dumps(data)))


def delete_checkin(month):
    with closing(_db()) as con, con:
        con.execute("DELETE FROM checkins WHERE month=?", (month,))
