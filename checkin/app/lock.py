"""The projection locked at the first check-in: 100,000 paths per rule, kept on disk.

About 120 MB per rule for a 25-year term. Files are memory-mapped, so a page only reads the rows it needs."""
import os
import shutil
from dataclasses import asdict
from pathlib import Path

import numpy as np

from . import engine as e, store


def _dir(lock_id):
    return Path(os.getenv("DATA_DIR", "/data")) / "locked" / lock_id


def create(plan, state, now):
    """Simulate from the balances of one check-in and replace any earlier lock."""
    lock_id = now.strftime("%Y%m%d%H%M%S%f")
    folder = _dir(lock_id)
    folder.mkdir(parents=True)
    pay, bal = e.forward_schedule(plan, state)
    try:
        for s in e.STRATEGIES:
            pots = np.lib.format.open_memmap(folder / f"{s}.npy", "w+", np.float32, (len(pay), e.N_LOCKED))
            sim = e.simulate(plan, s, state.savings, state.investments, pay, bal,
                             first_month=e.month_diff(plan.start, state.month), signal0=state.inv_return or 0.0,
                             skip_first_contrib=True, income0=state.income, n=e.N_LOCKED, out=pots)
            pots.flush()
            np.save(folder / f"{s}-failed.npy", sim.failed)
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    np.save(folder / "mortgage.npy", bal)
    old = store.load_lock()
    store.save_lock({"id": lock_id, "month": state.month, "made": now.strftime("%-d %B %Y"), "n": e.N_LOCKED,
                     "pot": state.pot, "income0": state.income, "plan": asdict(plan)})
    if old:
        shutil.rmtree(_dir(old["id"]), ignore_errors=True)


def remove():
    old = store.load_lock()
    if old:
        store.save_lock(None)
        shutil.rmtree(_dir(old["id"]), ignore_errors=True)


def paths(lock_id, strategy):
    f = _dir(lock_id)
    return np.load(f / f"{strategy}.npy", mmap_mode="r"), np.load(f / f"{strategy}-failed.npy"), np.load(f / "mortgage.npy")
