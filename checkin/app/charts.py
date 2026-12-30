"""Seaborn charts, returned as inline SVG. The path lines are a picture inside it, to keep pages small."""
import io
import threading

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.collections import LineCollection
from matplotlib.ticker import FuncFormatter

INK, MUTED, GRID, DEAD = "#191919", "#666666", "#e4e6ea", "#a9afb8"
POT, ACTUAL = "#257de0", "#f47230"
_lock = threading.Lock()  # pyplot is not thread safe


def paths(start, dead, alive, middle, mortgage, actual, narrow=False):
    """Dead paths in grey, live ones in blue, the real pot as dots.

    Row 0 of each array is the lock month; dead and alive are months x lines."""
    months = pd.period_range(start, periods=len(mortgage), freq="M").to_timestamp()
    x = mdates.date2num(months)
    with _lock, sns.axes_style("white", {"axes.edgecolor": GRID, "font.family": "sans-serif"}):
        fig, ax = plt.subplots(figsize=(5, 4.8) if narrow else (9.2, 4.6), dpi=170)
        for lines, colour, alpha, z in ((dead, DEAD, .75, 1), (alive, POT, .5, 2)):
            if lines.shape[1]:
                xy = np.stack([np.broadcast_to(x[:, None], lines.shape), lines], axis=2).transpose(1, 0, 2)
                ax.add_collection(LineCollection(xy, colors=colour, alpha=alpha, lw=.8, rasterized=True, zorder=z))
        ax.plot([], [], color=DEAD, lw=2, label="Dead")
        ax.plot([], [], color=POT, lw=2, label="Alive")
        if middle is not None:
            sns.lineplot(x=months, y=middle, color="#0e3d7e", lw=2, label="Middle of live paths", errorbar=None, ax=ax, zorder=3)
        ax.plot(months, mortgage, color=INK, lw=1.5, ls=(0, (6, 4)), label="Mortgage", zorder=4)
        sns.scatterplot(actual, x="month", y="pot", color=ACTUAL, s=70, edgecolor="white", linewidth=1.5,
                        label="You", ax=ax, zorder=5)
        drawn = np.concatenate([dead, alive], axis=1)
        top = np.percentile(drawn.max(axis=0), 94)
        low = 0 if len(x) > 72 else max(np.percentile(drawn.min(axis=0), 2) * .97, 0)
        ax.set_ylim(low, max(top, mortgage.max() * 1.05, actual.pot.max() * 1.05))
        ax.set_xlim(x[0] - (x[-1] - x[0]) * .015, x[-1])
        if len(x) > 72:
            ax.xaxis.set_major_locator(mdates.YearLocator(5))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        else:
            ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1,) if narrow else (1, 7)))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
        ax.yaxis.set_major_formatter(FuncFormatter(
            lambda v, _: "£0" if abs(v) < 1 else f"£{v / 1e6:.1f}M" if v >= 1e6 else f"£{v / 1000:.0f}K"))
        ax.grid(axis="y", color=GRID, lw=1)
        ax.set(xlabel="", ylabel="")
        ax.tick_params(colors=MUTED, labelsize=10, length=0)
        sns.despine(ax=ax, left=True)
        ax.legend(loc="lower center", bbox_to_anchor=(.5, 1), ncols=2 if narrow else 5, frameon=False,
                  fontsize=10, labelcolor=INK, handlelength=1.6, columnspacing=1.4)
        buf = io.StringIO()
        fig.savefig(buf, format="svg", bbox_inches="tight", transparent=True, metadata={"Date": None})
        plt.close(fig)
    svg = buf.getvalue()
    return svg[svg.index("<svg"):]
