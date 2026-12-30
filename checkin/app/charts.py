"""Seaborn charts, returned as inline SVG."""
import io
import threading

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.ticker import FuncFormatter

INK, MUTED, GRID = "#191919", "#666666", "#e4e6ea"
POT, ACTUAL = "#257de0", "#f47230"
_lock = threading.Lock()  # pyplot is not thread safe


def fan(pct, actual=None, narrow=False):
    """Percentile fan of the pot against the mortgage balance, with actuals as dots."""
    with _lock, sns.axes_style("white", {"axes.edgecolor": GRID, "font.family": "sans-serif"}):
        fig, ax = plt.subplots(figsize=(5, 4.4) if narrow else (9.2, 3.9))
        ax.fill_between(pct.month, pct.p10, pct.p90, color=POT, alpha=.12, lw=0, label="80% of paths")
        ax.fill_between(pct.month, pct.p25, pct.p75, color=POT, alpha=.22, lw=0, label="50% of paths")
        sns.lineplot(pct, x="month", y="p50", color=POT, lw=2, label="Middle path", errorbar=None, ax=ax)
        ax.plot(pct.month, pct.mortgage, color=MUTED, lw=1.5, ls=(0, (6, 4)), label="Mortgage balance")
        if actual is not None and len(actual):
            sns.scatterplot(actual, x="month", y="pot", color=ACTUAL, s=80, edgecolor="white", linewidth=2,
                            label="Your actual pot", ax=ax, zorder=5)
        span = (pct.month.iloc[-1] - pct.month.iloc[0]).days / 365
        if span > 6:
            ax.set_ylim(bottom=0)
            ax.xaxis.set_major_locator(mdates.YearLocator(5))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        else:
            ax.xaxis.set_major_locator(mdates.MonthLocator(interval=12 if narrow else 6))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: "£0" if abs(v) < 1 else f"£{v / 1e6:.1f}M" if v >= 1e6 else f"£{v / 1000:.0f}K"))
        ax.grid(axis="y", color=GRID, lw=1)
        ax.set(xlabel="", ylabel="")
        ax.margins(x=.02)
        ax.tick_params(colors=MUTED, labelsize=10, length=0)
        sns.despine(ax=ax, left=True)
        ax.legend(loc="lower center", bbox_to_anchor=(.5, 1), ncols=2 if narrow else 5, frameon=False,
                  fontsize=10, labelcolor=INK, handlelength=1.6, columnspacing=1.4)
        buf = io.StringIO()
        fig.savefig(buf, format="svg", bbox_inches="tight", transparent=True, metadata={"Date": None})
        plt.close(fig)
    svg = buf.getvalue()
    return svg[svg.index("<svg"):]


def actuals(records):
    return (
        pd.DataFrame(records, columns=["month", "pot"])
        .assign(month=lambda d: pd.to_datetime(d.month))
    )
