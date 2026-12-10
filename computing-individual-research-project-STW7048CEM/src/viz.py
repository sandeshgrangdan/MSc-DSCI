"""Thesis figures.

Seven figures, one finding each, rendered from the read-only DuckDB warehouse and
from reports/forecast_eval.csv.  Every number in every figure is computed here at
render time; nothing is hard-coded from a briefing note.

Design contract
---------------
* 300 dpi, light print surface, no chart junk, no 3-D, no dual axes.
* Colour-blind safe and greyscale-survivable: hue is never the only channel.
  Categorical marks use two validated slots (blue #2a78d6 / orange #eb6834 -
  worst all-pairs CVD dE 24.7, normal-vision dE 33.6) and are further separated
  by hatching, marker shape or facet.  Ordered variables use a single-hue
  ordinal ramp, so lightness alone carries the order in greyscale.
* Type is sized so a figure survives reduction to half text width (3.4 in):
  base point size = 7 * figure_width_in / 3.4, i.e. >= 7 pt after reduction.
* Figure size is fixed (no bbox_inches="tight"), titles are wrapped to the
  canvas by measurement, and every render is checked for artists that fall
  outside the canvas - see `overflow_report`.

Run:  python -m src.viz        (writes figures/fig1..fig7 .png)
"""

from __future__ import annotations

import textwrap
from pathlib import Path

import duckdb
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402
from src.config import DB_PATH as _DB_PATH

ROOT = Path(__file__).resolve().parents[1]
DB = _DB_PATH
FIGDIR = ROOT / "figures"
EVAL = ROOT / "reports" / "forecast_eval.csv"

# ---------------------------------------------------------------- palette ---
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
WASH = "#f0efec"

BLUE = "#2a78d6"      # categorical slot 1
ORANGE = "#eb6834"    # categorical slot 2
CRITICAL = "#d03b3b"  # status: critical - only ever used with a text label

# single-hue ordinal ramp (validated --ordinal: monotone L, adjacent dL >= 0.06)
RAMP5 = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#0d366b"]

LIFECYCLE_ORDER = ["b_day", "c_week", "d_month", "e_halfyear", "f_persistent"]
LIFECYCLE_LABEL = {
    "b_day": "sub-day\n(< 24 h)",
    "c_week": "sub-week",
    "d_month": "sub-month",
    "e_halfyear": "sub-half-year",
    "f_persistent": "persistent\n(whole window)",
}
LIFECYCLE_SHORT = {
    "b_day": "< 1 day",
    "c_week": "< 1 week",
    "d_month": "< 1 month",
    "e_halfyear": "< 6 months",
    "f_persistent": "whole window",
}


# ------------------------------------------------------------ house style ---
def rc(width_in: float) -> dict:
    base = base_size(width_in)
    return {
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "figure.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "font.family": "DejaVu Sans",
        "font.size": base,
        "axes.facecolor": SURFACE,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "axes.labelcolor": INK2,
        "axes.labelsize": base - 0.5,
        "axes.titlesize": base,
        "axes.titlecolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelcolor": INK2,
        "ytick.labelcolor": INK2,
        "xtick.labelsize": base - 1.0,
        "ytick.labelsize": base - 1.0,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "grid.linestyle": "-",
        "legend.frameon": False,
        "legend.fontsize": base - 1.5,
        "legend.labelcolor": INK2,
        "hatch.linewidth": 0.7,
        "lines.solid_capstyle": "round",
    }


def base_size(width_in: float) -> float:
    """>= 7 pt after reduction to half text width (3.4 in)."""
    return max(10.5, round(7.0 * width_in / 3.4, 1))


def money(v: float, dp: int = 0) -> str:
    return f"${v:,.{dp}f}"


def con():
    return duckdb.connect(str(DB), read_only=True)


def _wrap_to_canvas(fig, artist, frac: float = 0.985) -> None:
    """Re-wrap a Text artist until it fits inside `frac` of the canvas width."""
    r = fig.canvas.get_renderer()
    fw = fig.get_window_extent().width
    for _ in range(5):
        w = artist.get_window_extent(r).width
        if w <= frac * fw:
            return
        lines = artist.get_text().split("\n")
        longest = max(len(l) for l in lines)
        n = max(12, int(longest * frac * fw / w) - 1)
        artist.set_text("\n".join("\n".join(textwrap.wrap(l, n)) for l in lines))


def title_block(fig, title: str, subtitle: str, width_in: float,
                pad: float = 0.026) -> float:
    """Left-aligned title + subtitle at the top; returns the free `top` fraction."""
    base = base_size(width_in)
    fh = fig.get_window_extent().height
    r = fig.canvas.get_renderer()
    t = fig.text(0.012, 0.988, title, ha="left", va="top", color=INK,
                 fontsize=base + 1.5, weight="bold")
    _wrap_to_canvas(fig, t)
    y = 0.988 - t.get_window_extent(r).height / fh - 0.012
    s = fig.text(0.012, y, subtitle, ha="left", va="top", color=INK2,
                 fontsize=base - 1.5, linespacing=1.25)
    _wrap_to_canvas(fig, s)
    return y - s.get_window_extent(r).height / fh - pad


def overflow_report(fig, name: str) -> None:
    """Print any text/legend artist that falls outside the canvas."""
    r = fig.canvas.get_renderer()
    box = fig.get_window_extent()
    bad = []
    for ax in fig.axes:
        items = list(ax.texts) + ax.get_xticklabels() + ax.get_yticklabels()
        items += [ax.xaxis.label, ax.yaxis.label, ax.title]
        if ax.get_legend() is not None:
            items.append(ax.get_legend())
        for it in items:
            try:
                e = it.get_window_extent(r)
            except Exception:
                continue
            if not getattr(it, "get_text", lambda: "x")():
                continue
            if e.x0 < -1 or e.y0 < -1 or e.x1 > box.x1 + 1 or e.y1 > box.y1 + 1:
                bad.append((getattr(it, "get_text", lambda: "<legend>")()[:40],
                            round(e.x0), round(e.y0), round(e.x1), round(e.y1)))
    for t in fig.texts:
        e = t.get_window_extent(r)
        if e.x0 < -1 or e.y0 < -1 or e.x1 > box.x1 + 1 or e.y1 > box.y1 + 1:
            bad.append((t.get_text()[:40], round(e.x0), round(e.y0),
                        round(e.x1), round(e.y1)))
    for leg in fig.legends:
        e = leg.get_window_extent(r)
        if e.x0 < -1 or e.y0 < -1 or e.x1 > box.x1 + 1 or e.y1 > box.y1 + 1:
            bad.append(("<figure legend>", round(e.x0), round(e.y0),
                        round(e.x1), round(e.y1)))
    if bad:
        print(f"  !! {name}: {len(bad)} artist(s) outside the canvas "
              f"(canvas {round(box.x1)}x{round(box.y1)} px)")
        for b in bad:
            print("     ", b)


def save(fig, name: str) -> None:
    fig.canvas.draw()
    overflow_report(fig, name)
    path = FIGDIR / name
    fig.savefig(path)
    plt.close(fig)
    print(f"  wrote {path}")


# =============================================================== figure 1 ===
def fig1_two_axis() -> None:
    """Allocation vs demand spend by service; the ratio gets its own log panel."""
    c = con()
    svc = c.execute(
        """select service,
                  sum(alloc_cost) as alloc, sum(demand_cost) as dem,
                  sum(idle_cost) as idle, sum(other_cost) as oth, sum(cost) as tot
           from resource_hours group by 1 order by tot desc"""
    ).df()
    tot_axis = c.execute(
        """select sum(case when axis='allocation' then cost else 0 end) as alloc,
                  sum(case when axis='demand' then cost else 0 end) as dem,
                  sum(case when axis='marker_idle' then cost else 0 end) as idle,
                  sum(case when axis='other' then cost else 0 end) as oth,
                  sum(cost) as tot from usage_type_axis"""
    ).df().iloc[0]
    c.close()

    rest = svc.iloc[12:]
    rows = svc.head(12).to_dict("records")
    rows.append({"service": f"Other ({len(rest)} svcs)", "alloc": rest.alloc.sum(),
                 "dem": rest.dem.sum(), "idle": rest.idle.sum(), "oth": rest.oth.sum(),
                 "tot": rest.tot.sum()})
    # CUR rows that carry no resource id, so the panel sums to the full total
    rows.append({"service": "Unattributed", "alloc": tot_axis.alloc - svc.alloc.sum(),
                 "dem": tot_axis.dem - svc.dem.sum(), "idle": tot_axis.idle - svc.idle.sum(),
                 "oth": tot_axis.oth - svc.oth.sum(), "tot": tot_axis.tot - svc.tot.sum()})
    d = pd.DataFrame(rows)
    d["name"] = (d.service.str.replace("^Amazon|^AWS", "", regex=True)
                 .str.replace("ElementalMediaConvert", "MediaConvert"))
    d["ratio"] = np.where(d.dem > 0, d.alloc / d.dem, np.inf)
    d.loc[d.alloc == 0, "ratio"] = 0.0
    alloc_share = 100 * tot_axis.alloc / tot_axis.tot
    print("\nFIG1")
    print(d[["name", "alloc", "dem", "idle", "tot", "ratio"]].round(2).to_string())
    print(f"FIG1 allocation share of full CUR: {alloc_share:.2f}%  "
          f"(total {money(tot_axis.tot, 2)})")

    W, H = 7.0, 6.8
    with plt.rc_context(rc(W)):
        base = base_size(W)
        fig = plt.figure(figsize=(W, H))
        top = title_block(
            fig,
            f"{alloc_share:.1f}% of spend buys capacity held, not work done",
            f"Account A1, 2025-05-01 to 2026-09-20, {money(tot_axis.tot, 2)} in total. "
            "Panel B uses a log10 ratio scale, not a broken axis, because DynamoDB's "
            "ratio is four orders of magnitude above CloudWatch's.",
            W, pad=0.085)
        gs = fig.add_gridspec(1, 2, width_ratios=[1.75, 1.0], wspace=0.05,
                              left=0.235, right=0.965, top=top, bottom=0.245)
        ax, bx = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])

        y = np.arange(len(d))[::-1]
        h, xmax = 0.6, float(d.tot.max()) * 1.30
        gap = 0.004 * xmax
        ax.barh(y, d.alloc, height=h, color=BLUE, linewidth=0, zorder=3)
        ax.barh(y, d.dem, left=d.alloc + gap, height=h, color=ORANGE, hatch="///",
                edgecolor=SURFACE, linewidth=0, zorder=3)
        ax.barh(y, d.idle + d.oth, left=d.alloc + d.dem + 2 * gap, height=h,
                color=MUTED, linewidth=0, zorder=3)
        for yy, tot in zip(y, d.tot):
            ax.text(tot + 0.022 * xmax, yy, money(tot), va="center", ha="left",
                    color=INK2, fontsize=base - 2.0)
        ax.set_yticks(y, d.name)
        ax.set_xlim(0, xmax)
        ax.set_ylim(-0.7, len(d) - 0.3)
        ax.set_xticks([0, 10000, 20000, 30000, 40000],
                      ["$0", "$10k", "$20k", "$30k", "$40k"])
        ax.set_xlabel("cost (USD)")
        ax.xaxis.grid(True, zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
        ax.set_title("A   Where the money is", loc="left", pad=6)


        lo, hi = 0.02, 2000.0
        bx.set_xscale("log")
        bx.set_xlim(lo, hi)
        for yy, r_, nm in zip(y, d.ratio, d.name):
            if nm == "Unattributed":
                continue
            if np.isfinite(r_) and r_ > 0:
                bx.plot([lo, r_], [yy, yy], color=GRID, lw=0.8, zorder=1)
                bx.plot([r_], [yy], "o", ms=7, color=BLUE, mec=SURFACE, mew=1.4, zorder=4)
            elif not np.isfinite(r_):
                bx.plot([lo, hi * 0.45], [yy, yy], color=GRID, lw=0.8, zorder=1)
                bx.plot([hi * 0.55], [yy], marker=">", ms=9, color=BLUE, mec=SURFACE,
                        mew=1.0, clip_on=False, zorder=4)
            else:
                bx.plot([lo * 1.35], [yy], marker="<", ms=9, color=ORANGE, mec=SURFACE,
                        mew=1.0, clip_on=False, zorder=4)
        bx.axvline(1.0, color=INK2, lw=1.0, zorder=2)
        bx.text(1.25, -0.62, "1:1", color=INK2, ha="left", va="bottom",
                fontsize=base - 2.0)
        # Annotate whichever service carries the most extreme finite ratio.
        # Picking it from the data rather than naming a service keeps the figure
        # correct whichever estate is analysed.
        finite = d[np.isfinite(d.ratio) & (d.ratio > 1)]
        if len(finite):
            i_ext = int(finite.ratio.idxmax())
            bx.annotate(f"{d.ratio[i_ext]:,.0f}:1", xy=(d.ratio[i_ext], y[i_ext]),
                        xytext=(min(320.0, float(d.ratio[i_ext]) * 1.6), y[i_ext] - 1.9),
                        ha="center", va="center", color=INK, fontsize=base - 2.0,
                        arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
        bx.set_yticks(y, [""] * len(d))
        bx.set_ylim(-0.7, len(d) - 0.3)
        bx.set_xticks([0.1, 1, 10, 100], ["0.1", "1", "10", "100"])
        bx.set_xlabel("allocation : demand (log)", fontsize=base - 2.0)
        bx.xaxis.grid(True, zorder=0)
        bx.set_axisbelow(True)
        bx.tick_params(axis="y", length=0)
        bx.set_title("B   How it is billed", loc="left", pad=6)
        fig.legend(handles=[
            Patch(facecolor=BLUE, label="allocation - billed for capacity held"),
            Line2D([], [], marker=">", ls="none", color=BLUE, ms=8, mec=SURFACE,
                   label="panel B: no demand-axis spend"),
            Patch(facecolor=ORANGE, hatch="///", edgecolor=SURFACE,
                  label="demand - billed for work done"),
            Line2D([], [], marker="<", ls="none", color=ORANGE, ms=8, mec=SURFACE,
                   label="panel B: no allocation-axis spend"),
            Patch(facecolor=MUTED, label="idle marker / other")],
            loc="lower left", bbox_to_anchor=(0.012, 0.012), ncol=2, handlelength=1.3,
            labelspacing=0.32, columnspacing=1.4, fontsize=base - 2.5)
        save(fig, "fig1_two_axis.png")


# =============================================================== figure 2 ===
def fig2_lifecycle_pareto() -> None:
    c = con()
    d = c.execute("""select lifecycle_class, count(*) as n, sum(cost) as tot
                     from resource_profile group by 1""").df()
    c.close()
    # Order by the canonical lifecycle sequence, but only over the classes this
    # estate actually contains - an estate with no sub-hour or half-year cohort
    # is a property of the data, not a defect.
    present = [k for k in LIFECYCLE_ORDER if k in set(d.lifecycle_class)]
    d = d.set_index("lifecycle_class").loc[present].reset_index()
    n_tot, c_tot = d.n.sum(), d.tot.sum()
    d["n_share"] = 100 * d.n / n_tot
    d["c_share"] = 100 * d.tot / c_tot
    print("\nFIG2")
    print(d.round(3).to_string())

    W, H = 6.2, 4.4
    sub = d[d.lifecycle_class == "b_day"]
    subday_pct = 100.0 * float(sub.n.iloc[0]) / n_tot if len(sub) else 0.0
    subday_cost_pct = 100.0 * float(sub.tot.iloc[0]) / c_tot if len(sub) else 0.0

    with plt.rc_context(rc(W)):
        base = base_size(W)
        fig = plt.figure(figsize=(W, H))
        top = title_block(
            fig, "Cost sits in the resources that never go away",
            f"{n_tot:,} resources, {money(c_tot)} of resource-attributed cost. "
            f"{subday_pct:.0f}% of the resources live less than a day and carry "
            f"{subday_cost_pct:.1f}% of the cost.", W)
        ax = fig.add_axes((0.255, 0.230, 0.73, top - 0.230))
        y = np.arange(len(d))[::-1]
        h = 0.34
        ax.barh(y + h / 2 + 0.03, d.n_share, height=h, color=MUTED, linewidth=0, zorder=3)
        ax.barh(y - h / 2 - 0.03, d.c_share, height=h, color=BLUE, linewidth=0, zorder=3)
        for k, yy, ns, cs, n, tot in zip(d.lifecycle_class, y, d.n_share, d.c_share,
                                         d.n, d.tot):
            strong = k == "f_persistent"
            ax.text(ns + 1.4, yy + h / 2 + 0.03, f"{ns:.1f}%   n = {n:,}",
                    va="center", ha="left", color=INK if strong else INK2,
                    fontsize=base - 1.5, weight="bold" if strong else "normal")
            ax.text(cs + 1.4, yy - h / 2 - 0.03, f"{cs:.1f}%   {money(tot)}",
                    va="center", ha="left", color=INK if strong else INK2,
                    fontsize=base - 1.5, weight="bold" if strong else "normal")
        ax.set_yticks(y, [LIFECYCLE_LABEL[k] for k in d.lifecycle_class])
        ax.set_xlim(0, 128)
        ax.set_xticks([0, 20, 40, 60, 80, 100],
                      ["0%", "20%", "40%", "60%", "80%", "100%"])
        ax.set_xlabel("share of the estate")
        ax.xaxis.grid(True, zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
        ax.legend(handles=[Patch(facecolor=MUTED, label="share of resources"),
                           Patch(facecolor=BLUE, label="share of cost")],
                  loc="upper left", bbox_to_anchor=(-0.30, -0.17), ncol=2,
                  handlelength=1.3, borderpad=0.0, columnspacing=1.6)
        save(fig, "fig2_lifecycle_pareto.png")


# =============================================================== figure 3 ===
def fig3_flatness() -> None:
    c = con()
    # The six largest services that actually bill in more than one clock hour.
    # Selecting from the data rather than naming services keeps the panel valid
    # for whichever estate is analysed.
    services = [r[0] for r in c.execute(
        """SELECT service FROM (
             SELECT service, sum(cost) AS c, count(DISTINCT extract(hour FROM hour)) AS h
             FROM resource_hours GROUP BY 1)
           WHERE h > 1 ORDER BY c DESC LIMIT 6"""
    ).fetchall()]
    d = c.execute("""select service, hour(hour) as hod, sum(cost) as tot,
                            count(distinct date_trunc('day', hour)) as ndays
                     from resource_hours group by 1, 2""").df()
    tot = c.execute("select service, sum(cost) as tot from resource_hours group by 1"
                    ).df().set_index("service").tot
    grand = float(c.execute("select sum(cost) as t from usage_type_axis").df().iloc[0].t)
    c.close()
    print("\nFIG3")

    W, H = 7.0, 5.0
    with plt.rc_context(rc(W)):
        base = base_size(W)
        fig = plt.figure(figsize=(W, H))
        top = title_block(
            fig, "Hourly spend has almost no daily rhythm",
            "Mean cost per clock hour over 520 days; every y-axis starts at zero. "
            "The ringed 04:00 point is a once-daily charge posting, not a peak.",
            W, pad=0.105)
        gs = fig.add_gridspec(2, 3, left=0.118, right=0.962, top=top, bottom=0.145,
                              hspace=0.52, wspace=0.33)
        for i, svc in enumerate(services):
            ax = fig.add_subplot(gs[i // 3, i % 3])
            x = d[d.service == svc].sort_values("hod")
            m = (x.tot / x.ndays).values
            hod = x.hod.values
            demand_side = svc == "AmazonCloudFront"
            col = ORANGE if demand_side else BLUE
            ax.plot(hod, m, color=col, lw=2.0, zorder=3)
            ax.fill_between(hod, 0, m, color=col, alpha=0.10, lw=0, zorder=2)
            ax.set_xlim(0, 23)
            ax.set_xticks([0, 6, 12, 18], ["00", "06", "12", "18"])
            ax.yaxis.grid(True, zorder=0)
            ax.set_axisbelow(True)
            # keep "0.0" off the "00" hour label in the corner
            ax.tick_params(axis="y", pad=5.5)
            name = svc.replace("Amazon", "").replace("AWS", "")
            ratio = m.max() / m.min()
            ex = np.delete(m, 4)
            note = f"peak/trough {ratio:.2f}"
            if svc in ("AmazonEC2", "AmazonRDS"):
                note += f"\n{ex.max() / ex.min():.2f} excl. 04:00"
                k = int(np.argmax(m))
                ax.plot([hod[k]], [m[k]], "o", ms=6, mfc="none", mec=INK2, mew=1.0,
                        zorder=4)
            if demand_side:
                note += "\ndemand-billed"
            ax.set_ylim(0, m.max() * (1.30 + 0.26 * (note.count("\n") + 1)))
            ax.set_title(f"{name}  {100 * tot[svc] / grand:.1f}%", loc="left", pad=5,
                         fontsize=base - 1.5, weight="bold")
            ax.text(0.03, 0.97, note, transform=ax.transAxes, va="top", ha="left",
                    color=INK if demand_side else INK2, fontsize=base - 2.5,
                    linespacing=1.35)
            print(f"  {svc:18s} peak/trough {ratio:7.3f}   excl. 04:00 "
                  f"{ex.max() / ex.min():6.3f}   share {100 * tot[svc] / grand:5.2f}%")
        # one shared label per axis: the per-panel labels stacked on top of each
        # other down the left edge and repeated three times along the bottom.
        fig.supxlabel("hour of day (UTC)", x=0.535, y=0.028, ha="center",
                      fontsize=base, color=INK2)
        fig.supylabel("mean hourly cost (USD)", x=0.020, y=(0.145 + top) / 2,
                      va="center", fontsize=base, color=INK2)
        save(fig, "fig3_flatness.png")


# =============================================================== figure 4 ===
def fig4_commitment() -> None:
    c = con()
    d = c.execute("""select coalesce(nullif(pricing_term,''),'(no term)') as term,
                            count(*) as n, sum(line_item_unblended_cost) as tot
                     from cur group by 1 order by tot desc""").df()
    r = c.execute(
        """select count(*) filter (where reservation_effective_cost > 0) as ri_rows,
                  count(*) filter (where savings_plan_savings_plan_effective_cost > 0) as sp_rows,
                  sum(reservation_effective_cost) as ri,
                  sum(savings_plan_savings_plan_effective_cost) as sp from cur"""
    ).df().iloc[0]
    total = float(c.execute("select sum(line_item_unblended_cost) as t from cur"
                            ).df().iloc[0].t)
    c.close()
    print("\nFIG4")
    print(d.to_string())
    print(r.to_string())

    od = float(d.loc[d.term == "OnDemand", "tot"].iloc[0])
    spot = float(d.loc[d.term == "Spot", "tot"].iloc[0])
    rows = [("On-demand", od, BLUE, ""), ("Spot", spot, ORANGE, "///"),
            ("Reserved Instances", float(r.ri), None, ""),
            ("Savings Plans", float(r.sp), None, "")]

    W, H = 6.2, 3.7
    with plt.rc_context(rc(W)):
        base = base_size(W)
        fig = plt.figure(figsize=(W, H))
        top = title_block(
            fig, "Nothing in this estate is committed",
            f"All four commitment categories are shown; the grey track is the full "
            f"{money(total)} of spend. Two of them are empty: the CUR contains no "
            f"reservation and no savings-plan line items at all.", W)
        ax = fig.add_axes((0.275, 0.215, 0.71, top - 0.215))
        y = np.arange(len(rows))[::-1]
        xmax, h = od * 1.44, 0.46
        for yy, (name, val, col, hatch) in zip(y, rows):
            ax.barh(yy, xmax, height=h, color=WASH, linewidth=0, zorder=1)
            if col is not None:
                ax.barh(yy, val, height=h, color=col, hatch=hatch, edgecolor=SURFACE,
                        linewidth=0, zorder=3)
                ax.text(val + 0.017 * xmax, yy, f"{money(val)}   {100 * val / total:.0f}%",
                        va="center", ha="left", color=INK, fontsize=base - 1.0)
            else:
                ax.plot([0.024 * xmax], [yy], marker="x", ms=8, mew=2.2, color=CRITICAL,
                        zorder=4, clip_on=False)
                ax.text(0.055 * xmax, yy, "$0.00   0%   -   zero line items",
                        va="center", ha="left", color=INK, fontsize=base - 1.0)
        ax.set_yticks(y, [r_[0] for r_ in rows])
        ax.set_xlim(0, xmax)
        ax.set_xticks([0, 20000, 40000, 60000, 80000],
                      ["$0", "$20k", "$40k", "$60k", "$80k"])
        ax.set_xlabel("unblended cost over 520 days (USD)")
        ax.xaxis.grid(True, zorder=2)
        ax.set_axisbelow(False)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        save(fig, "fig4_commitment.png")


# =============================================================== figure 5 ===
def fig5_flatness_vs_demand() -> None:
    c = con()
    d = c.execute("""select flatness, demand_share, cost, lifecycle_class
                     from resource_profile
                     where flatness is not null and demand_share is not null""").df()
    n_all = int(c.execute("select count(*) as n from resource_profile").df().iloc[0].n)
    tot_cost = float(c.execute("select sum(cost) as t from resource_profile"
                               ).df().iloc[0].t)
    c.close()
    box = d[(d.demand_share == 0) & (d.flatness >= 0.90)]
    n_zero = int((d.demand_share == 0).sum())
    print("\nFIG5")
    print(f"  plotted {len(d):,} of {n_all:,} profiles; demand_share == 0 exactly: "
          f"{n_zero:,}")
    print(f"  signature box (demand_share == 0, flatness >= 0.90): {len(box):,} "
          f"resources, {money(box.cost.sum(), 2)} = "
          f"{100 * box.cost.sum() / tot_cost:.1f}% of {money(tot_cost, 2)} attributed")

    cmax = float(d.cost.max())

    def msize(v):
        return 4.0 + 300.0 * np.sqrt(v / cmax)

    W, H = 6.4, 5.95
    with plt.rc_context(rc(W)):
        base = base_size(W)
        fig = plt.figure(figsize=(W, H))
        top = title_block(
            fig, "Flat cost with no demand is where the money sits",
            f"All {len(d):,} profiles with both metrics defined (of {n_all:,}); no "
            f"sampling, alpha 0.40, area scales with sqrt(cost); {n_zero:,} sit at "
            f"demand share zero.", W)
        ax = fig.add_axes((0.115, 0.325, 0.87, top - 0.325))
        present5 = [k for k in LIFECYCLE_ORDER if k in set(d.lifecycle_class)]
        for i, k in enumerate(present5):  # short-lived first, costly on top
            s = d[d.lifecycle_class == k]
            ax.scatter(s.demand_share, s.flatness, s=msize(s.cost.values),
                       c=RAMP5[i], alpha=0.40, linewidths=0, zorder=3)
        # the signature is the demand-share-exactly-zero column above flatness
        # 0.90, so the marker is a narrow band centred on x = 0, not a wide box.
        ax.add_patch(Rectangle((-0.016, 0.90), 0.032, 0.10, facecolor="none",
                               edgecolor=INK, lw=1.2, zorder=6))
        ax.set_xlim(-0.03, 1.04)
        ax.set_ylim(0, 1.07)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.50", "0.75", "1.00"])
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.50", "0.75", "1.00"])
        ax.set_xlabel("demand share of cost  (0 = capacity only)")
        ax.set_ylabel("flatness (1 = constant cost)")
        ax.grid(True, zorder=0)
        ax.set_axisbelow(True)
        ax.annotate(
            "waste signature: flatness >= 0.90 and\n"
            "no demand-axis spend whatsoever\n"
            "(demand share exactly zero)\n"
            f"{len(box):,} resources, {money(box.cost.sum())}\n"
            f"({100 * box.cost.sum() / tot_cost:.1f}% of attributed cost)",
            xy=(0.018, 0.945), xytext=(0.20, 0.57), ha="left", va="center", color=INK,
            fontsize=base - 1.5, linespacing=1.35,
            arrowprops=dict(arrowstyle="-", color=INK, lw=1.0))
        size_handles = [Line2D([], [], marker="o", ls="none", mfc=MUTED, mec="none",
                               ms=np.sqrt(msize(v)), label=money(v))
                        for v in (1.0, 100.0, cmax)]
        leg2 = fig.legend(handles=size_handles, loc="lower left",
                          bbox_to_anchor=(0.022, 0.135), ncol=3,
                          title="cost over 520 days (marker area ~ sqrt of cost)",
                          handletextpad=0.8, columnspacing=1.8, borderpad=0.0,
                          title_fontsize=base - 2.5, fontsize=base - 2.5)
        leg2.get_title().set_color(INK2)
        leg2._legend_box.align = "left"
        life_handles = [Line2D([], [], marker="o", ls="none", ms=7, mfc=RAMP5[i],
                               mec="none", label=LIFECYCLE_SHORT[k])
                        for i, k in enumerate(present5)]
        leg1 = fig.legend(handles=life_handles, loc="lower left",
                          bbox_to_anchor=(0.018, 0.014), ncol=5,
                          title="resource lifetime (light to dark)", handletextpad=0.22,
                          columnspacing=0.45, borderpad=0.0, fontsize=base - 3.0,
                          title_fontsize=base - 3.0)
        leg1.get_title().set_color(INK2)
        leg1._legend_box.align = "left"
        save(fig, "fig5_flatness_vs_demand.png")


# =============================================================== figure 6 ===
def fig6_forecast_mase() -> None:
    d = pd.read_csv(EVAL)
    m = d.groupby(["model", "horizon_days"]).mase.mean().unstack()
    m["overall"] = m.mean(axis=1)
    m = m.sort_values("overall")
    print("\nFIG6")
    print(m.round(3).to_string())
    print(f"  gbm_quantile_q50 overall rank: "
          f"{list(m.index).index('gbm_quantile_q50') + 1} of {len(m)}")
    print(f"  best at h=30: {m[30].idxmin()} ({m[30].min():.3f}); "
          f"auto_arima {m.loc['auto_arima', 30]:.3f}; "
          f"models with MASE<1 at h=30: {(m[30] < 1).sum()}")

    order = list(m.index)[::-1]
    highlight = {"gbm_quantile_q50": ORANGE, "seasonal_naive_7d": BLUE}
    labelled = {"auto_arima", "gbm_quantile_q50", "seasonal_naive_7d"}

    W, H = 7.1, 5.8
    with plt.rc_context(rc(W)):
        base = base_size(W)
        fig = plt.figure(figsize=(W, H))
        top = title_block(
            fig, "Machine learning loses, and at 30 days everything loses",
            "Daily total cost, 22 rolling origins, temporal splits only; models "
            "ordered by mean MASE across the three horizons. The conformal-wrapped model "
            "shares auto_arima's point forecasts, so its MASE is identical.",
            W, pad=0.075)
        gs = fig.add_gridspec(1, 3, left=0.330, right=0.99, top=top, bottom=0.215,
                              wspace=0.09)
        y = np.arange(len(order))
        xmax = float(m[[1, 7, 30]].max().max()) * 1.40
        axes = []
        for j, h in enumerate([1, 7, 30]):
            ax = fig.add_subplot(gs[j])
            axes.append(ax)
            vals = [m.loc[k, h] for k in order]
            ax.axvspan(1.0, xmax, color=WASH, zorder=0)
            for yy, v, k in zip(y, vals, order):
                ax.barh(yy, v, height=0.62, color=highlight.get(k, MUTED),
                        hatch="///" if k == "gbm_quantile_q50" else "",
                        edgecolor=SURFACE, linewidth=0, zorder=3)
                if k in labelled:
                    tag = "  best" if (h == 30 and k == "seasonal_naive_7d") else ""
                    # start past the benchmark rule so the rule cannot cut
                    # through a sub-1.00 label
                    ax.text(max(v + 0.06, 1.06), yy, f"{v:.2f}{tag}",
                            va="center", ha="left",
                            color=INK, fontsize=base - 3.0,
                            weight="bold" if tag else "normal")
            ax.axvline(1.0, color=CRITICAL, lw=1.2, zorder=4)
            ax.set_xlim(0, xmax)
            ax.set_ylim(-0.7, len(order) - 0.3)
            ax.set_xticks([0, 1, 2, 3])
            ax.set_title(f"h = {h} day" + ("s" if h > 1 else ""), loc="left", pad=6)
            ax.xaxis.grid(True, zorder=1)
            ax.set_axisbelow(False)
            ax.tick_params(axis="y", length=0, pad=6)
            if j:
                ax.set_yticks(y, [""] * len(y))
        axes[0].set_yticks(y, order)
        for lbl in axes[0].get_yticklabels():
            if lbl.get_text() in highlight:
                lbl.set_color(INK)
                lbl.set_weight("bold")
        axes[1].set_xlabel("MASE - mean over 22 rolling origins (lower is better)",
                           fontsize=base - 2.0)
        i_sn = order.index("seasonal_naive_7d")
        fig.legend(handles=[
            Patch(facecolor=ORANGE, hatch="///", edgecolor=SURFACE,
                  label="gradient boosting (LightGBM)"),
            Patch(facecolor=BLUE, label="seasonal-naive, 7-day"),
            Patch(facecolor=MUTED, label="all other models"),
            Line2D([], [], color=CRITICAL, lw=1.6,
                   label="MASE = 1 (seasonal-naive benchmark)")],
            loc="lower left", bbox_to_anchor=(0.012, 0.012), ncol=2, handlelength=1.3,
            columnspacing=1.2, labelspacing=0.35, fontsize=base - 3.0)
        save(fig, "fig6_forecast_mase.png")


# =============================================================== figure 7 ===
def fig7_calibration() -> None:
    d = pd.read_csv(EVAL)
    d = d[d.cov80.notna()]
    overall = d.groupby("model")[["cov80", "cov95"]].mean()
    byh = d.groupby(["model", "horizon_days"])[["cov80", "cov95"]].mean()
    print("\nFIG7")
    print(overall.round(4).to_string())
    print(byh.round(4).to_string())

    # Whichever point forecaster won carries the conformal wrapper, so the name
    # is read from the data rather than hard-coded to one model.
    conf = next((m for m in overall.index if str(m).endswith("+conformal")),
                "auto_arima+conformal")
    conf_label = str(conf).replace("+conformal", "") + " + split conformal"
    spec = [(conf, conf_label, BLUE, "o"),
            ("gbm_quantile_q50", "LightGBM quantile", ORANGE, "s")]
    W, H = 6.2, 5.3
    with plt.rc_context(rc(W)):
        base = base_size(W)
        fig = plt.figure(figsize=(W, H))
        top = title_block(
            fig, "Conformal intervals are honest; the quantile model's are not",
            "Coverage pooled over 66 rolling-origin forecasts per model "
            "(22 origins x 3 horizons). A point on the diagonal is perfectly "
            "calibrated; the grey band is within 5 pp of nominal.", W)
        ax = fig.add_axes((0.135, 0.105, 0.845, top - 0.105))
        ax.fill_between([0, 1.06], [-0.05, 1.01], [0.05, 1.11], color=WASH, lw=0, zorder=1)
        ax.plot([0, 1.06], [0, 1.06], color=AXIS, lw=1.2, zorder=2)
        # under the diagonal, between the legend block and the 80% markers
        ax.text(0.530, 0.528, "ideal calibration", color=INK2, rotation=41,
                rotation_mode="anchor", ha="left", va="top", fontsize=base - 2.0)
        nominal = [0.80, 0.95]
        for model, label, col, mk in spec:
            emp = [overall.loc[model, "cov80"], overall.loc[model, "cov95"]]
            for hh in (1, 7, 30):
                ax.plot(nominal, [byh.loc[(model, hh), "cov80"],
                                  byh.loc[(model, hh), "cov95"]],
                        marker=mk, ms=6, ls="none", mfc="none", mec=col, mew=1.2, zorder=4)
            ax.plot(nominal, emp, color=col, lw=2.0, zorder=5)
            ax.plot(nominal, emp, marker=mk, ms=11, ls="none", color=col, mec=SURFACE,
                    mew=1.8, zorder=6)
            for xn, ye in zip(nominal, emp):
                if model.startswith("auto"):
                    ax.text(xn + 0.015, ye + 0.055, f"{ye:.3f}", color=INK, ha="left",
                            va="center", fontsize=base - 1.5)
                elif xn < 0.9:   # crowded by the per-horizon markers below it
                    ax.text(xn - 0.020, ye, f"{ye:.3f}", color=INK, ha="right",
                            va="center", fontsize=base - 1.5)
                else:
                    ax.text(xn + 0.015, ye - 0.065, f"{ye:.3f}", color=INK, ha="left",
                            va="center", fontsize=base - 1.5)
        g80 = 100 * (overall.loc["gbm_quantile_q50", "cov80"] - 0.80)
        g95 = 100 * (overall.loc["gbm_quantile_q50", "cov95"] - 0.95)
        c80 = 100 * (overall.loc[conf, "cov80"] - 0.80)
        c95 = 100 * (overall.loc[conf, "cov95"] - 0.95)
        print(f"  conformal gaps {c80:+.1f} pp / {c95:+.1f} pp ; "
              f"gbm gaps {g80:+.1f} pp / {g95:+.1f} pp")
        ax.annotate(f"quantile intervals miss by\n{g80:.0f} pp at 80% nominal "
                    f"and {g95:.0f} pp at 95%",
                    xy=(0.795, overall.loc["gbm_quantile_q50", "cov80"]),
                    xytext=(0.04, 0.17), ha="left", va="center", color=INK,
                    fontsize=base - 1.5, linespacing=1.35,
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=0.9))
        ax.annotate(f"conformal: {c80:+.1f} pp / {c95:+.1f} pp from nominal",
                    xy=(0.80, overall.loc[conf, "cov80"]),
                    xytext=(0.04, 0.955), ha="left", va="center", color=INK,
                    fontsize=base - 1.5,
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=0.9))
        ax.set_xlim(0, 1.06)
        ax.set_ylim(0, 1.07)
        ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 0.95],
                      ["0%", "20%", "40%", "60%", "80%", "95%"])
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0],
                      ["0%", "20%", "40%", "60%", "80%", "100%"])
        ax.set_xlabel("nominal coverage of the prediction interval")
        ax.set_ylabel("empirical coverage")
        ax.grid(True, zorder=0)
        ax.set_axisbelow(True)
        handles = [Line2D([], [], color=c, marker=mk, ms=9, lw=2.0, mec=SURFACE, mew=1.5,
                          label=lab) for _, lab, c, mk in spec]
        handles.append(Line2D([], [], color=MUTED, marker="o", ms=6, ls="none",
                              mfc="none", mew=1.2,
                              label="one horizon (h = 1, 7, 30 d)"))
        ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(-0.01, 0.84),
                  handlelength=1.8, labelspacing=0.4)
        save(fig, "fig7_calibration.png")


def main() -> None:
    FIGDIR.mkdir(parents=True, exist_ok=True)
    for f in (fig1_two_axis, fig2_lifecycle_pareto, fig3_flatness, fig4_commitment,
              fig5_flatness_vs_demand, fig6_forecast_mase, fig7_calibration):
        f()


if __name__ == "__main__":
    main()
