"""
Module 5: Visualizer
--------------------
Dark-theme, professional-quant-style charts. All figures are saved to
`output/figures/` as 150-DPI PNGs and also returned by the function so
they can be displayed inline in a Jupyter notebook.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
import seaborn as sns


# ----------------------------------------------------------------------
# Style
# ----------------------------------------------------------------------
DARK_BG    = "#0E1117"
PANEL_BG   = "#161B22"
GRID_COLOR = "#2D333B"
TEXT_COLOR = "#E6EDF3"
GREEN      = "#2ECC71"
RED        = "#E74C3C"
BLUE       = "#5DADE2"
GOLD       = "#F1C40F"
PURPLE     = "#A569BD"

QUINTILE_PALETTE = ["#2ECC71", "#76D7C4", "#5DADE2", "#F1C40F", "#E74C3C"]


def apply_dark_style() -> None:
    """Idempotent: configure matplotlib + seaborn for dark, quant-style charts."""
    sns.set_theme(style="darkgrid")
    plt.rcParams.update({
        "figure.facecolor":   DARK_BG,
        "axes.facecolor":     PANEL_BG,
        "savefig.facecolor":  DARK_BG,
        "axes.edgecolor":     GRID_COLOR,
        "axes.labelcolor":    TEXT_COLOR,
        "axes.titlecolor":    TEXT_COLOR,
        "xtick.color":        TEXT_COLOR,
        "ytick.color":        TEXT_COLOR,
        "text.color":         TEXT_COLOR,
        "grid.color":         GRID_COLOR,
        "grid.linestyle":     "--",
        "grid.alpha":         0.4,
        "legend.facecolor":   PANEL_BG,
        "legend.edgecolor":   GRID_COLOR,
        "legend.labelcolor":  TEXT_COLOR,
        "font.size":          11,
        "axes.titlesize":     14,
        "axes.titleweight":   "bold",
        "axes.labelsize":     11,
        "figure.dpi":         110,
    })


def _save(fig, name: str, out_dir: str | Path) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    return path


# ----------------------------------------------------------------------
# 1. IC time series for the three components
# ----------------------------------------------------------------------
def plot_component_ic_series(
    ic_series_by_factor: dict[str, pd.Series],
    out_dir: str | Path = "output/figures",
    fname: str = "01_component_ic_series.png",
):
    apply_dark_style()
    fig, ax = plt.subplots(figsize=(13, 5.5))
    colors = {"AbnVolume": BLUE, "AbnVolatility": PURPLE, "ShortTermReturn": GOLD}
    for name, series in ic_series_by_factor.items():
        ax.plot(series.index, series.values,
                label=name, lw=1.4, color=colors.get(name, TEXT_COLOR), alpha=0.85)
    ax.axhline(0, color=TEXT_COLOR, lw=0.7, alpha=0.6)
    ax.set_title("IC time series — three sentiment sub-factors")
    ax.set_ylabel("Spearman IC")
    ax.set_xlabel("Month")
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.legend(loc="lower left", ncols=3)
    return _save(fig, fname, out_dir), fig


# ----------------------------------------------------------------------
# 2. Composite IC + rolling IC
# ----------------------------------------------------------------------
def plot_composite_ic(
    ic_report,
    out_dir: str | Path = "output/figures",
    fname: str = "02_composite_ic.png",
):
    apply_dark_style()
    fig, ax = plt.subplots(figsize=(13, 5.5))
    ic = ic_report.ic_series
    bar_colors = [GREEN if v > 0 else RED for v in ic.fillna(0).values]
    ax.bar(ic.index, ic.fillna(0).values, width=20, color=bar_colors,
           alpha=0.55, label="Monthly IC")
    ax.plot(ic_report.rolling_12m.index, ic_report.rolling_12m.values,
            color=GOLD, lw=2.2, label="12-month rolling IC mean")
    ax.axhline(0, color=TEXT_COLOR, lw=0.7, alpha=0.6)
    ax.axhline(ic_report.mean, color=BLUE, lw=1.0, ls="--",
               label=f"IC mean = {ic_report.mean:+.3f}")
    ax.set_title(
        f"Composite-factor IC  |  mean={ic_report.mean:+.3f}  "
        f"t-stat={ic_report.t_stat:+.2f}  hit={ic_report.hit_rate:.0%}  "
        f"N={int(ic_report.ic_series.notna().sum())}"
    )
    ax.set_ylabel("Spearman IC")
    ax.legend(loc="lower left")
    return _save(fig, fname, out_dir), fig


# ----------------------------------------------------------------------
# 3. Quintile average monthly returns
# ----------------------------------------------------------------------
def plot_quintile_avg_returns(
    avg_monthly_return: pd.Series,
    out_dir: str | Path = "output/figures",
    fname: str = "03_quintile_avg_returns.png",
):
    apply_dark_style()
    series = avg_monthly_return.drop(labels=["LongShort"], errors="ignore")
    fig, ax = plt.subplots(figsize=(9, 5.5))
    bars = ax.bar(series.index, series.values * 100,
                  color=QUINTILE_PALETTE[: len(series)])
    for b, v in zip(bars, series.values):
        ax.text(b.get_x() + b.get_width() / 2,
                v * 100 + (0.05 if v >= 0 else -0.05),
                f"{v*100:+.2f}%",
                ha="center", va="bottom" if v >= 0 else "top",
                fontsize=10, color=TEXT_COLOR)
    ax.axhline(0, color=TEXT_COLOR, lw=0.7, alpha=0.6)
    ax.set_title("Average monthly return by sentiment quintile (Q1=low → Q5=high)")
    ax.set_ylabel("Monthly return (%)")
    return _save(fig, fname, out_dir), fig


# ----------------------------------------------------------------------
# 4. Cumulative NAV curves for the 5 quintiles + benchmark
# ----------------------------------------------------------------------
def plot_quintile_nav(
    nav_df: pd.DataFrame,
    benchmark_nav: pd.Series | None = None,
    out_dir: str | Path = "output/figures",
    fname: str = "04_quintile_nav.png",
):
    apply_dark_style()
    fig, ax = plt.subplots(figsize=(13, 6.2))
    q_cols = [c for c in nav_df.columns if c.startswith("Q")]
    for c, color in zip(q_cols, QUINTILE_PALETTE):
        ax.plot(nav_df.index, nav_df[c], lw=2.0, label=c, color=color)
    if benchmark_nav is not None and len(benchmark_nav) > 0:
        ax.plot(benchmark_nav.index, benchmark_nav.values,
                lw=2.2, ls="--", color=TEXT_COLOR, alpha=0.8, label="SPY")
    ax.set_title("Cumulative NAV by sentiment quintile (start = 1.0)")
    ax.set_ylabel("Net asset value")
    ax.legend(loc="upper left", ncols=2)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    return _save(fig, fname, out_dir), fig


# ----------------------------------------------------------------------
# 5. Long-short NAV vs SPY
# ----------------------------------------------------------------------
def plot_long_short_vs_spy(
    long_short_nav: pd.Series,
    spy_nav: pd.Series,
    out_dir: str | Path = "output/figures",
    fname: str = "05_long_short_vs_spy.png",
):
    apply_dark_style()
    fig, ax = plt.subplots(figsize=(13, 6))
    ax.plot(long_short_nav.index, long_short_nav.values,
            lw=2.2, color=GREEN, label="Long-Short (Q1 − Q5)")
    ax.plot(spy_nav.index, spy_nav.values,
            lw=2.0, ls="--", color=BLUE, label="SPY (benchmark)")
    ax.axhline(1, color=TEXT_COLOR, lw=0.7, alpha=0.5)
    ax.set_title("Long low-sentiment, short high-sentiment vs SPY")
    ax.set_ylabel("Net asset value (start = 1.0)")
    ax.legend(loc="upper left")
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    return _save(fig, fname, out_dir), fig


# ----------------------------------------------------------------------
# 6. IC by window
# ----------------------------------------------------------------------
def plot_ic_by_window(
    table: pd.DataFrame,
    out_dir: str | Path = "output/figures",
    fname: str = "06_ic_by_window.png",
):
    apply_dark_style()
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar([str(int(w)) + "d" for w in table.index],
                  table["IC_mean"].values,
                  color=[GREEN if v >= 0 else RED for v in table["IC_mean"].values])
    for b, v, t in zip(bars, table["IC_mean"].values, table["IC_t_stat"].values):
        ax.text(b.get_x() + b.get_width() / 2,
                v + (0.002 if v >= 0 else -0.002),
                f"IC={v:+.3f}\nt={t:+.2f}",
                ha="center", va="bottom" if v >= 0 else "top",
                fontsize=10, color=TEXT_COLOR)
    ax.axhline(0, color=TEXT_COLOR, lw=0.6, alpha=0.6)
    ax.set_title("Composite IC across different daily look-back windows")
    ax.set_ylabel("Mean Spearman IC")
    ax.set_xlabel("Window (trading days)")
    return _save(fig, fname, out_dir), fig


# ----------------------------------------------------------------------
# 7. In-sample vs out-of-sample comparison
# ----------------------------------------------------------------------
def plot_is_vs_oos(
    is_oos: dict,
    out_dir: str | Path = "output/figures",
    fname: str = "07_in_vs_out_of_sample.png",
):
    apply_dark_style()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    for ax, label, color in zip(
        axes,
        ["in_sample", "out_of_sample"],
        [BLUE, GOLD],
    ):
        avg = is_oos[label]["avg_monthly_return"].drop(
            labels=["LongShort"], errors="ignore")
        ic_summary = is_oos[label]["ic_summary"]
        ax.bar(avg.index, avg.values * 100,
               color=QUINTILE_PALETTE[: len(avg)])
        ax.axhline(0, color=TEXT_COLOR, lw=0.6, alpha=0.6)
        title = label.replace("_", " ").title()
        ax.set_title(
            f"{title}\nIC={ic_summary['IC_mean']:+.3f}  "
            f"t={ic_summary['IC_t_stat']:+.2f}  "
            f"N={ic_summary['n_months']}"
        )
        ax.set_ylabel("Avg monthly return (%)")
    return _save(fig, fname, out_dir), fig


# ----------------------------------------------------------------------
# 8. IC by market regime
# ----------------------------------------------------------------------
def plot_ic_by_regime(
    table: pd.DataFrame,
    out_dir: str | Path = "output/figures",
    fname: str = "08_ic_by_regime.png",
):
    apply_dark_style()
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = {"bull": GREEN, "sideways": BLUE, "bear": RED}
    bars = ax.bar(
        table.index,
        table["IC_mean"].values,
        color=[colors.get(name, TEXT_COLOR) for name in table.index],
    )
    for b, v, t, n in zip(bars, table["IC_mean"].values,
                          table["IC_t_stat"].values, table["n_months"].values):
        if pd.isna(v):
            continue
        ax.text(b.get_x() + b.get_width() / 2,
                v + (0.003 if v >= 0 else -0.003),
                f"IC={v:+.3f}\nt={t:+.2f}\nN={int(n)}",
                ha="center", va="bottom" if v >= 0 else "top",
                fontsize=10, color=TEXT_COLOR)
    ax.axhline(0, color=TEXT_COLOR, lw=0.6, alpha=0.6)
    ax.set_title("Composite IC by SPY 200-day-MA market regime")
    ax.set_ylabel("Mean Spearman IC")
    return _save(fig, fname, out_dir), fig


# ----------------------------------------------------------------------
# 9. Fama-MacBeth regression results table (rendered as an image)
# ----------------------------------------------------------------------
def plot_fama_macbeth_table(
    fmb: pd.DataFrame,
    out_dir: str | Path = "output/figures",
    fname: str = "09_fama_macbeth.png",
):
    apply_dark_style()
    fig, ax = plt.subplots(figsize=(9, 0.55 * (len(fmb) + 2)))
    ax.axis("off")
    cell = fmb.round(5).reset_index().rename(columns={"index": "regressor"})
    tbl = ax.table(
        cellText=cell.values,
        colLabels=cell.columns,
        loc="center",
        cellLoc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(11)
    tbl.scale(1.05, 1.55)

    # Color the t-stat column: green for >1.96, red for <-1.96
    t_col = list(cell.columns).index("t_stat")
    for i, row in enumerate(cell.values, start=1):
        t = row[t_col]
        color = TEXT_COLOR
        if pd.notna(t):
            if t > 1.96:   color = GREEN
            elif t < -1.96: color = RED
        tbl[(i, t_col)].get_text().set_color(color)

    # Header styling
    for j in range(len(cell.columns)):
        tbl[(0, j)].set_facecolor("#22272E")
        tbl[(0, j)].get_text().set_color(TEXT_COLOR)
        tbl[(0, j)].get_text().set_weight("bold")
    for i in range(1, len(cell) + 1):
        for j in range(len(cell.columns)):
            tbl[(i, j)].set_facecolor(PANEL_BG)
            if not (i == 0 or (i > 0 and j == t_col)):
                tbl[(i, j)].get_text().set_color(TEXT_COLOR)

    ax.set_title("Fama-MacBeth regression (sentiment + controls)",
                 color=TEXT_COLOR, weight="bold", pad=12)
    return _save(fig, fname, out_dir), fig


# ----------------------------------------------------------------------
# Optimization v2 — new plots
# ----------------------------------------------------------------------
def plot_window_freq_table(
    summary: pd.DataFrame,
    out_dir: str | Path = "output/figures/optimization_v2",
    fname: str = "v2_01_window_freq_summary.png",
):
    """Render the window×frequency sweep summary as a styled table image."""
    apply_dark_style()
    show = summary.copy()
    show["IC_mean"]    = show["IC_mean"].map(lambda x: f"{x:+.4f}")
    show["IC_std"]     = show["IC_std"].map(lambda x: f"{x:.4f}")
    show["IC_t_stat"]  = show["IC_t_stat"].map(lambda x: f"{x:+.2f}")
    show["IC_hit_rate"]= show["IC_hit_rate"].map(lambda x: f"{x:.1%}")
    show["n_periods"]  = show["n_periods"].astype(int)

    fig, ax = plt.subplots(figsize=(11, 0.45 * (len(show) + 2.5)))
    ax.axis("off")
    tbl = ax.table(
        cellText=show.values,
        colLabels=show.columns,
        loc="center",
        cellLoc="center",
    )
    tbl.auto_set_font_size(False); tbl.set_fontsize(11); tbl.scale(1.05, 1.55)

    # locate t-stat column
    t_col = list(show.columns).index("IC_t_stat")
    for j in range(len(show.columns)):
        tbl[(0, j)].set_facecolor("#22272E")
        tbl[(0, j)].get_text().set_color(TEXT_COLOR)
        tbl[(0, j)].get_text().set_weight("bold")
    # highlight the best row (smallest t-stat → reversal)
    best_idx = summary["IC_t_stat"].idxmin()
    for i, row_idx in enumerate(summary.index, start=1):
        for j in range(len(show.columns)):
            tbl[(i, j)].set_facecolor(PANEL_BG)
            tbl[(i, j)].get_text().set_color(TEXT_COLOR)
        if row_idx == best_idx:
            for j in range(len(show.columns)):
                tbl[(i, j)].set_facecolor("#143C2A")  # subtle green highlight
                tbl[(i, j)].get_text().set_color(GREEN)
                tbl[(i, j)].get_text().set_weight("bold")
        # tint t-stat by sign
        try:
            t_val = float(summary.iloc[i-1]["IC_t_stat"])
            tbl[(i, t_col)].get_text().set_color(GREEN if t_val < 0 else RED)
            tbl[(i, t_col)].get_text().set_weight("bold")
        except Exception:
            pass
    ax.set_title("Window × rebalance-frequency sweep (best = most negative IC t-stat)",
                 color=TEXT_COLOR, weight="bold", pad=12)
    return _save(fig, fname, out_dir), fig


def plot_vix_state_ic(
    ic_tbl: pd.DataFrame,
    title: str,
    out_dir: str | Path = "output/figures/optimization_v2",
    fname: str = "v2_05_vix_state_ic.png",
):
    """Bar plot of composite IC under each VIX state (low/medium/high)."""
    apply_dark_style()
    fig, ax = plt.subplots(figsize=(9, 5.5))
    colors = {"low": BLUE, "medium": GOLD, "high": RED}
    order = [s for s in ["low", "medium", "high"] if s in ic_tbl.index]
    vals = np.array([ic_tbl.loc[s, "IC_mean"] for s in order], dtype=float)
    ts   = np.array([ic_tbl.loc[s, "IC_t_stat"] for s in order], dtype=float)
    ns   = np.array([ic_tbl.loc[s, "n_periods"] for s in order], dtype=float)

    bars = ax.bar(order, vals, color=[colors[s] for s in order])
    # Set y-limits with enough headroom for labels on both sides of zero
    lo = min(0, np.nanmin(vals)) * 1.45 if np.any(vals < 0) else -0.005
    hi = max(0, np.nanmax(vals)) * 1.45 if np.any(vals > 0) else 0.005
    if hi - lo < 0.01:
        pad = 0.005
        lo, hi = lo - pad, hi + pad
    ax.set_ylim(lo, hi)

    # Place labels just outside the bar. Tiny (near-zero) bars get their
    # label *below* zero so they never collide with the chart title.
    span = hi - lo
    offset = span * 0.025
    near_zero = span * 0.06   # threshold for "essentially zero" bars
    for b, v, t, n in zip(bars, vals, ts, ns):
        if pd.isna(v):
            continue
        if abs(v) < near_zero:
            # tiny bar: anchor the label just below zero to avoid the title
            y, va = -offset, "top"
        elif v > 0:
            y, va = v + offset, "bottom"
        else:
            y, va = v - offset, "top"
        ax.text(b.get_x() + b.get_width() / 2, y,
                f"IC={v:+.3f}\nt={t:+.2f}\nN={int(n)}",
                ha="center", va=va, fontsize=10, color=TEXT_COLOR)
    ax.axhline(0, color=TEXT_COLOR, lw=0.7, alpha=0.6)
    ax.set_title(title, pad=14)
    ax.set_ylabel("Composite IC")
    ax.set_xlabel("VIX state")
    return _save(fig, fname, out_dir), fig


def plot_conditional_strategy_table(
    cond_summary: pd.DataFrame,
    title: str = "Conditional strategy across VIX thresholds",
    out_dir: str | Path = "output/figures/optimization_v2",
    fname: str = "v2_06_conditional_strategy.png",
):
    """Render the threshold-sweep table as an image."""
    apply_dark_style()
    show = cond_summary.copy()
    # pretty threshold column
    show.index = show.index.map(
        lambda x: "always on" if not np.isfinite(x) else f"VIX>{x:g}"
    )
    show = show.reset_index().rename(columns={"index": "strategy"})

    def fmt_pct(x): return f"{x*100:+.2f}%" if pd.notna(x) else "n/a"
    def fmt_num(x): return f"{x:.2f}" if pd.notna(x) else "n/a"
    def fmt_int(x): return str(int(x)) if pd.notna(x) else "n/a"

    fmt_map = {
        "ann_return":   fmt_pct,
        "ann_vol":      fmt_pct,
        "sharpe":       fmt_num,
        "max_drawdown": fmt_pct,
        "calmar":       fmt_num,
        "hit_rate":     fmt_pct,
        "pct_active":   fmt_pct,
        "n_periods":    fmt_int,
    }
    for col, fn in fmt_map.items():
        if col in show.columns:
            show[col] = show[col].map(fn)

    fig, ax = plt.subplots(figsize=(13, 0.5 * (len(show) + 2.5)))
    ax.axis("off")
    tbl = ax.table(
        cellText=show.values,
        colLabels=show.columns,
        loc="center",
        cellLoc="center",
    )
    tbl.auto_set_font_size(False); tbl.set_fontsize(11); tbl.scale(1.0, 1.55)
    for j in range(len(show.columns)):
        tbl[(0, j)].set_facecolor("#22272E")
        tbl[(0, j)].get_text().set_color(TEXT_COLOR)
        tbl[(0, j)].get_text().set_weight("bold")
    for i in range(1, len(show) + 1):
        for j in range(len(show.columns)):
            tbl[(i, j)].set_facecolor(PANEL_BG)
            tbl[(i, j)].get_text().set_color(TEXT_COLOR)
    ax.set_title(title, color=TEXT_COLOR, weight="bold", pad=12)
    return _save(fig, fname, out_dir), fig


def plot_final_strategy_comparison(
    nav_dict: dict[str, pd.Series],
    out_dir: str | Path = "output/figures/optimization_v2",
    fname: str = "v2_07_final_strategy_nav.png",
    title: str = "Final strategy comparison",
):
    """Overlay multiple NAV curves (start = 1.0)."""
    apply_dark_style()
    fig, ax = plt.subplots(figsize=(13, 6.2))
    palette = [GREEN, GOLD, BLUE, PURPLE, RED, TEXT_COLOR]
    for (name, nav), color in zip(nav_dict.items(), palette):
        ax.plot(nav.index, nav.values, lw=2.0, label=name, color=color)
    ax.axhline(1, color=TEXT_COLOR, lw=0.6, alpha=0.5)
    ax.set_title(title)
    ax.set_ylabel("Net asset value")
    ax.legend(loc="upper left")
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    return _save(fig, fname, out_dir), fig


# ----------------------------------------------------------------------
# Optimization v3 — ML factor plots
# ----------------------------------------------------------------------
def plot_strategy_comparison_table(
    table: pd.DataFrame,
    title: str = "Strategy comparison",
    out_dir: str | Path = "output/figures/optimization_v3_ml",
    fname: str = "v3_01_strategy_comparison.png",
    pct_cols: tuple = ("IC_mean", "ann_return", "max_drawdown"),
    fig_height_per_row: float = 0.55,
):
    """Render a multi-strategy comparison table as a styled image."""
    apply_dark_style()
    show = table.copy()

    def _fmt(col, v):
        if pd.isna(v): return "n/a"
        if col in pct_cols:
            return f"{v*100:+.2f}%" if col == "ann_return" or col == "max_drawdown" else f"{v:+.4f}"
        if "t_stat" in col: return f"{v:+.2f}"
        if col in ("sharpe", "calmar", "IC_t_stat", "IC_std"):
            return f"{v:.2f}" if col != "IC_std" else f"{v:.4f}"
        if col in ("hit_rate", "IC_hit_rate"): return f"{v:.1%}"
        if col == "n_months" or col == "n_periods": return str(int(v))
        if isinstance(v, (int, np.integer)): return str(int(v))
        return f"{v:.4f}"

    for c in show.columns:
        show[c] = show[c].map(lambda x, c=c: _fmt(c, x))
    cell_text = show.reset_index().values
    col_labels = [show.index.name or ""] + list(show.columns)

    n = len(show)
    fig, ax = plt.subplots(figsize=(min(1.7 * len(col_labels) + 3, 18),
                                    max(2.2, fig_height_per_row * (n + 2.5))))
    ax.axis("off")
    tbl = ax.table(cellText=cell_text, colLabels=col_labels,
                   loc="center", cellLoc="center")
    tbl.auto_set_font_size(False); tbl.set_fontsize(11); tbl.scale(1.05, 1.55)
    for j in range(len(col_labels)):
        tbl[(0, j)].set_facecolor("#22272E")
        tbl[(0, j)].get_text().set_color(TEXT_COLOR)
        tbl[(0, j)].get_text().set_weight("bold")
    for i in range(1, n + 1):
        for j in range(len(col_labels)):
            tbl[(i, j)].set_facecolor(PANEL_BG)
            tbl[(i, j)].get_text().set_color(TEXT_COLOR)
    ax.set_title(title, color=TEXT_COLOR, weight="bold", pad=12)
    return _save(fig, fname, out_dir), fig


def plot_feature_importance(
    importance_series: pd.Series,
    title: str = "LightGBM feature importance (mean gain across walk-forward fits)",
    out_dir: str | Path = "output/figures/optimization_v3_ml",
    fname: str = "v3_05_feature_importance.png",
):
    """Horizontal bar chart of mean gain importance per feature."""
    apply_dark_style()
    s = importance_series.sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(10, 0.4 * max(6, len(s)) + 1.5))
    colors = [BLUE if "abs_" in n else GOLD if "_x_" in n else GREEN for n in s.index]
    ax.barh(s.index, s.values, color=colors)
    for i, v in enumerate(s.values):
        ax.text(v + s.values.max() * 0.01, i, f"{v:,.0f}",
                va="center", color=TEXT_COLOR, fontsize=10)
    ax.set_title(title)
    ax.set_xlabel("Mean gain (LightGBM)")
    return _save(fig, fname, out_dir), fig


def plot_feature_importance_heatmap(
    importance_by_date: pd.DataFrame,
    title: str = "Feature importance over time",
    out_dir: str | Path = "output/figures/optimization_v3_ml",
    fname: str = "v3_06_feature_importance_heatmap.png",
):
    """Per-fit normalized feature-importance heatmap (rows = fits, cols = features)."""
    apply_dark_style()
    norm = importance_by_date.div(importance_by_date.sum(axis=1), axis=0)
    fig, ax = plt.subplots(figsize=(12, 5.5))
    im = ax.imshow(norm.T.values, aspect="auto", cmap="viridis",
                   extent=[0, len(norm), 0, norm.shape[1]])
    ax.set_yticks(np.arange(norm.shape[1]) + 0.5)
    ax.set_yticklabels(norm.columns[::-1])  # imshow flips Y
    # x ticks at first/last/middle date
    xticks = np.linspace(0, len(norm) - 1, num=min(6, len(norm))).astype(int)
    ax.set_xticks(xticks + 0.5)
    ax.set_xticklabels([str(d.date()) for d in norm.index[xticks]], rotation=30, ha="right")
    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("Share of gain per fit", color=TEXT_COLOR)
    cbar.ax.yaxis.set_tick_params(color=TEXT_COLOR)
    for t in cbar.ax.get_yticklabels(): t.set_color(TEXT_COLOR)
    ax.set_title(title)
    return _save(fig, fname, out_dir), fig


def plot_shap_summary(
    shap_values: np.ndarray,
    feature_values: pd.DataFrame,
    title: str = "SHAP summary — final LightGBM fit",
    out_dir: str | Path = "output/figures/optimization_v3_ml",
    fname: str = "v3_07_shap_summary.png",
):
    """Beeswarm-style SHAP summary, dark-theme friendly."""
    apply_dark_style()
    try:
        import shap
    except ImportError:
        return None, None
    # shap's matplotlib helper draws into the current figure
    fig = plt.figure(figsize=(11, 6.5))
    shap.summary_plot(shap_values, feature_values, show=False, plot_size=None,
                      color_bar_label="Feature value")
    fig = plt.gcf()
    fig.set_facecolor(DARK_BG)
    ax = plt.gca()
    ax.set_facecolor(PANEL_BG)
    for spine in ax.spines.values():
        spine.set_color(GRID_COLOR)
    ax.tick_params(colors=TEXT_COLOR)
    ax.set_xlabel(ax.get_xlabel(), color=TEXT_COLOR)
    ax.set_title(title, color=TEXT_COLOR, weight="bold")
    for txt in ax.get_yticklabels() + ax.get_xticklabels():
        txt.set_color(TEXT_COLOR)
    return _save(fig, fname, out_dir), fig


# ----------------------------------------------------------------------
# Optimization v4 — NLP factor plots
# ----------------------------------------------------------------------
def plot_correlation_heatmap(
    corr: pd.DataFrame,
    title: str = "Cross-component correlation",
    out_dir: str | Path = "output/figures/optimization_v4_nlp",
    fname: str = "v4_03_correlation_heatmap.png",
):
    """Cross-sectional correlation heatmap between factor components."""
    apply_dark_style()
    fig, ax = plt.subplots(figsize=(8, 6.5))
    cmap = sns.diverging_palette(10, 150, s=85, l=55, as_cmap=True)
    im = ax.imshow(corr.values, cmap=cmap, vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=25, ha="right")
    ax.set_yticks(range(len(corr.index)))
    ax.set_yticklabels(corr.index)
    for i in range(corr.shape[0]):
        for j in range(corr.shape[1]):
            v = corr.values[i, j]
            ax.text(j, i, f"{v:+.2f}", ha="center", va="center",
                    color="white" if abs(v) > 0.4 else TEXT_COLOR, fontsize=11)
    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.04)
    cbar.set_label("Correlation", color=TEXT_COLOR)
    cbar.ax.yaxis.set_tick_params(color=TEXT_COLOR)
    for t in cbar.ax.get_yticklabels(): t.set_color(TEXT_COLOR)
    ax.set_title(title, pad=12)
    return _save(fig, fname, out_dir), fig


def plot_coverage_bar(
    coverage_per_ticker: pd.Series,
    title: str = "News headlines per ticker (recent window)",
    out_dir: str | Path = "output/figures/optimization_v4_nlp",
    fname: str = "v4_00_coverage.png",
):
    """Histogram of headlines-per-ticker, useful for coverage disclosure."""
    apply_dark_style()
    fig, ax = plt.subplots(figsize=(11, 5))
    s = coverage_per_ticker.dropna()
    ax.hist(s.values, bins=30, color=BLUE, alpha=0.85, edgecolor=PANEL_BG)
    median = s.median(); mean = s.mean()
    ax.axvline(median, color=GOLD, lw=2.0, label=f"median = {median:.0f}")
    ax.axvline(mean,   color=GREEN, lw=2.0, ls="--", label=f"mean   = {mean:.1f}")
    ax.set_title(title)
    ax.set_xlabel("headlines fetched")
    ax.set_ylabel("# tickers")
    ax.legend()
    return _save(fig, fname, out_dir), fig


# ----------------------------------------------------------------------
# 10. Strategy KPI summary
# ----------------------------------------------------------------------
def plot_kpi_table(
    long_short_stats: dict,
    spy_stats: dict,
    out_dir: str | Path = "output/figures",
    fname: str = "10_kpi_summary.png",
):
    apply_dark_style()
    fmt = lambda x, p: ("n/a" if (x is None or pd.isna(x))
                       else f"{x*100:.2f}%" if p == "pct" else f"{x:.2f}")
    rows = [
        ["Annualised return", fmt(long_short_stats["ann_return"], "pct"), fmt(spy_stats["ann_return"], "pct")],
        ["Annualised vol",    fmt(long_short_stats["ann_vol"], "pct"),    fmt(spy_stats["ann_vol"], "pct")],
        ["Sharpe ratio",      fmt(long_short_stats["sharpe"], "num"),     fmt(spy_stats["sharpe"], "num")],
        ["Max drawdown",      fmt(long_short_stats["max_drawdown"], "pct"), fmt(spy_stats["max_drawdown"], "pct")],
        ["Calmar ratio",      fmt(long_short_stats["calmar"], "num"),     fmt(spy_stats["calmar"], "num")],
        ["Hit rate",          fmt(long_short_stats["hit_rate"], "pct"),   fmt(spy_stats["hit_rate"], "pct")],
        ["# months",          str(int(long_short_stats["n_months"])),     str(int(spy_stats["n_months"]))],
    ]
    fig, ax = plt.subplots(figsize=(10, 0.55 * (len(rows) + 2)))
    ax.axis("off")
    tbl = ax.table(
        cellText=rows,
        colLabels=["Metric", "Long-Short (Q1 − Q5)", "SPY"],
        loc="center",
        cellLoc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(11)
    tbl.scale(1.05, 1.6)
    for j in range(3):
        tbl[(0, j)].set_facecolor("#22272E")
        tbl[(0, j)].get_text().set_color(TEXT_COLOR)
        tbl[(0, j)].get_text().set_weight("bold")
    for i in range(1, len(rows) + 1):
        for j in range(3):
            tbl[(i, j)].set_facecolor(PANEL_BG)
            tbl[(i, j)].get_text().set_color(TEXT_COLOR)
    ax.set_title("Strategy KPI summary", color=TEXT_COLOR, weight="bold", pad=12)
    return _save(fig, fname, out_dir), fig
