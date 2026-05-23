"""
Optimization v2
---------------
Two extensions to the baseline sentiment factor:

1. Window optimization
   Build the composite factor with shorter daily look-back windows
   (5 / 10 / 15 / 20 trading days) against a fixed 252-day baseline,
   sampled either at month-ends or every-other-Friday (bi-weekly).

2. VIX-conditional strategy
   Use the CBOE volatility index to switch the long-short on/off:
   trade only when VIX is above a chosen threshold (or above the rolling
   75th percentile), otherwise sit in cash (0 % return).

The module reuses FactorPanel from factor_builder and the analyzer /
backtester pipelines unchanged — just feeds them new factor and return
panels keyed by the chosen rebalance dates.
"""

from __future__ import annotations

import io
import urllib.request
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

from .data_loader import to_wide
from .factor_builder import FactorPanel, cs_zscore
from .analyzer import information_coefficient
from .backtester import perf_stats, run_quintile_backtest, nav_curves


# ----------------------------------------------------------------------
# Rebalance sample dates
# ----------------------------------------------------------------------
def sample_dates(daily_index: pd.DatetimeIndex, freq: str) -> pd.DatetimeIndex:
    """
    Return the rebalance sample dates (always a subset of `daily_index`).

    freq:
        'ME'       — last trading day of each calendar month
        'biweekly' — every other Friday-aligned trading day (≈10 trading days apart)
    """
    di = pd.DatetimeIndex(daily_index)
    if freq == "ME":
        # last trading day inside each calendar month
        out = di.to_series().resample("ME").last().dropna().values
        return pd.DatetimeIndex(out)
    elif freq == "biweekly":
        fridays = pd.date_range(di.min(), di.max(), freq="W-FRI")
        biweekly_targets = fridays[::2]
        sampled = []
        di_arr = di.values
        for t in biweekly_targets:
            mask = di <= t
            if mask.any():
                sampled.append(di[mask][-1])
        return pd.DatetimeIndex(sorted(set(sampled)))
    else:
        raise ValueError(f"unknown freq: {freq}")


def periods_per_year(freq: str) -> int:
    return {"ME": 12, "biweekly": 26}[freq]


# ----------------------------------------------------------------------
# Factor panel v2 (configurable window + rebalance freq + 252d baseline)
# ----------------------------------------------------------------------
def build_factor_panel_v2(
    prices_long: pd.DataFrame,
    window_days: int,
    baseline_days: int = 252,
    rebalance: str = "ME",
    winsor_std: float = 3.0,
) -> FactorPanel:
    """
    Optimized factor construction:

      AbnVolume     = mean(volume in last `window_days`)
                      / mean(volume in the `baseline_days` BEFORE the window)
      AbnVolatility = std(daily ret in last `window_days`)
                      / std(daily ret in the `baseline_days` BEFORE the window)
      ShortTermReturn = cumulative return over last `window_days`

    Then z-score cross-sectionally (winsorize ±winsor_std), equal-weight
    average → composite, z-score again.

    Sampled at month-end or every-other-Friday depending on `rebalance`.
    `monthly_ret` in the returned panel is actually the period return
    over the chosen rebalance horizon (months or 2 weeks).
    """
    px = to_wide(prices_long, "Adj Close").sort_index()
    vol = to_wide(prices_long, "Volume").sort_index()
    ret = px.pct_change()

    w = window_days

    # --- daily aggregates ---
    cur_vol  = vol.rolling(w, min_periods=max(3, w // 2)).mean()
    cur_vola = ret.rolling(w, min_periods=max(3, w // 2)).std()
    cur_ret  = px.pct_change(w)

    # baseline: rolling over baseline_days BEFORE the current window
    # i.e. shift by w days so the windows don't overlap
    base_vol  = vol.shift(w).rolling(baseline_days, min_periods=baseline_days // 2).mean()
    base_vola = ret.shift(w).rolling(baseline_days, min_periods=baseline_days // 2).std()

    abn_vol_d  = cur_vol / base_vol
    abn_vola_d = cur_vola / base_vola
    st_ret_d   = cur_ret

    # --- sample at rebalance dates ---
    dates = sample_dates(px.index, rebalance)
    abn_vol  = abn_vol_d.reindex(dates)
    abn_vola = abn_vola_d.reindex(dates)
    st_ret   = st_ret_d.reindex(dates)
    px_smp   = px.reindex(dates)
    period_ret = px_smp.pct_change()      # realized return between consecutive samples

    cols = sorted(set(abn_vol.columns) & set(abn_vola.columns) & set(st_ret.columns))
    abn_vol  = abn_vol[cols]
    abn_vola = abn_vola[cols]
    st_ret   = st_ret[cols]
    period_ret = period_ret[cols]

    # --- cross-sectional z-scores ---
    z_vol  = cs_zscore(abn_vol,  winsor_std)
    z_vola = cs_zscore(abn_vola, winsor_std)
    z_ret  = cs_zscore(st_ret,   winsor_std)

    stack = pd.concat([z_vol, z_vola, z_ret], keys=["v", "s", "r"])
    composite_raw = stack.groupby(level=1).mean()
    composite_raw = composite_raw.reindex(index=dates, columns=cols)
    composite = cs_zscore(composite_raw, winsor_std)

    return FactorPanel(
        abn_vol=abn_vol, abn_vola=abn_vola, st_ret=st_ret,
        abn_vol_z=z_vol, abn_vola_z=z_vola, st_ret_z=z_ret,
        composite=composite,
        monthly_ret=period_ret,   # period_ret (label kept for compatibility)
    )


# ----------------------------------------------------------------------
# Window × Frequency sweep
# ----------------------------------------------------------------------
def window_freq_summary(
    prices_long: pd.DataFrame,
    windows: list[int] = (5, 10, 15, 20),
    frequencies: list[str] = ("ME", "biweekly"),
    baseline_days: int = 252,
) -> pd.DataFrame:
    """
    Build the composite factor for each (window, freq) combination and
    report IC mean / t-stat / hit rate. Returns a long table sorted by
    IC t-stat (best first; under the reversal hypothesis this is the
    most negative).
    """
    rows = []
    for w in windows:
        for f in frequencies:
            fp = build_factor_panel_v2(
                prices_long, window_days=w, baseline_days=baseline_days, rebalance=f,
            )
            rep = information_coefficient(fp.composite, fp.monthly_ret)
            row = {
                "window_days": w,
                "rebalance": f,
                "IC_mean": rep.mean,
                "IC_std":  rep.std,
                "IC_t_stat": rep.t_stat,
                "IC_hit_rate": rep.hit_rate,
                "n_periods": int(rep.ic_series.notna().sum()),
            }
            rows.append(row)
    df = pd.DataFrame(rows)
    # Best = most negative t-stat (reversal). Caller can re-sort if testing momentum.
    df = df.sort_values("IC_t_stat").reset_index(drop=True)
    return df


def best_combo(summary: pd.DataFrame, prefer: str = "reversal") -> dict:
    """
    Pick the strongest (window, freq) combination from a sweep summary.
    prefer='reversal' → most negative IC t-stat (our hypothesis)
    prefer='abs'      → largest |t-stat| regardless of sign
    """
    if prefer == "reversal":
        row = summary.sort_values("IC_t_stat").iloc[0]
    elif prefer == "abs":
        row = summary.iloc[summary["IC_t_stat"].abs().argmax()]
    else:
        raise ValueError(prefer)
    return {
        "window_days": int(row["window_days"]),
        "rebalance": str(row["rebalance"]),
        "IC_mean": float(row["IC_mean"]),
        "IC_t_stat": float(row["IC_t_stat"]),
        "IC_hit_rate": float(row["IC_hit_rate"]),
    }


# ----------------------------------------------------------------------
# VIX data + state classification
# ----------------------------------------------------------------------
def download_vix(
    start: str,
    end: str,
    cache_path: str | Path = "data/vix.parquet",
) -> pd.DataFrame:
    """Download and cache ^VIX daily close from yfinance."""
    cache_path = Path(cache_path)
    if cache_path.exists():
        return pd.read_parquet(cache_path)
    df = yf.download("^VIX", start=start, end=end,
                     auto_adjust=False, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.reset_index().rename(columns={"Date": "date"})
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache_path, index=False)
    return df


def vix_state_fixed(
    vix_df: pd.DataFrame,
    low_thresh: float = 20.0,
    high_thresh: float = 25.0,
) -> pd.Series:
    """
    Daily VIX state by fixed thresholds:
        VIX <= low_thresh        → 'low'   (low fear)
        low_thresh < VIX <= high_thresh → 'medium'
        VIX  > high_thresh       → 'high'  (high fear)
    """
    s = vix_df.set_index("date")["Close"].astype(float).sort_index()
    out = pd.Series("medium", index=s.index, dtype="object")
    out[s <= low_thresh] = "low"
    out[s > high_thresh] = "high"
    return out


def vix_state_percentile(
    vix_df: pd.DataFrame,
    lookback: int = 252,
    q_high: float = 0.75,
    q_low: float = 0.25,
) -> pd.Series:
    """
    Daily VIX state by rolling percentile over the past `lookback` days:
        VIX above q_high   → 'high'
        VIX below q_low    → 'low'
        else               → 'medium'
    """
    s = vix_df.set_index("date")["Close"].astype(float).sort_index()
    hi = s.rolling(lookback, min_periods=60).quantile(q_high)
    lo = s.rolling(lookback, min_periods=60).quantile(q_low)
    out = pd.Series("medium", index=s.index, dtype="object")
    out[s >= hi] = "high"
    out[s <= lo] = "low"
    return out


def vix_value_at(vix_df: pd.DataFrame, target_dates: pd.DatetimeIndex) -> pd.Series:
    """Look up the VIX close on or before each target date."""
    s = vix_df.set_index("date")["Close"].astype(float).sort_index()
    return s.reindex(target_dates, method="ffill")


def vix_state_at(
    daily_state: pd.Series,
    target_dates: pd.DatetimeIndex,
) -> pd.Series:
    """Map a daily VIX state series onto rebalance sample dates."""
    return daily_state.reindex(target_dates, method="ffill")


# ----------------------------------------------------------------------
# Conditional IC and Conditional Strategy
# ----------------------------------------------------------------------
def conditional_ic_by_state(
    fp: FactorPanel,
    vix_state_daily: pd.Series,
    state_names: tuple[str, ...] = ("low", "medium", "high"),
) -> pd.DataFrame:
    """IC summary on `fp.composite` restricted to each VIX state."""
    ic = information_coefficient(fp.composite, fp.monthly_ret).ic_series
    state_at_sample = vix_state_at(vix_state_daily, ic.index)
    rows = []
    for name in state_names:
        sub = ic[state_at_sample == name].dropna()
        if len(sub) < 4:
            rows.append({"state": name, "IC_mean": np.nan, "IC_std": np.nan,
                         "IC_t_stat": np.nan, "IC_hit_rate": np.nan,
                         "n_periods": int(len(sub))})
            continue
        mean = sub.mean(); std = sub.std(ddof=1); n = len(sub)
        rows.append({
            "state": name,
            "IC_mean": mean,
            "IC_std": std,
            "IC_t_stat": mean / (std / np.sqrt(n)) if std > 0 else np.nan,
            "IC_hit_rate": (sub > 0).mean(),
            "n_periods": int(n),
        })
    return pd.DataFrame(rows).set_index("state")


def conditional_strategy(
    long_short_ret: pd.Series,
    vix_at_sample: pd.Series,
    threshold: float,
    fallback: str = "cash",
    eq_weight_ret: pd.Series | None = None,
) -> pd.Series:
    """
    Replace the long-short return with `fallback` whenever VIX <= threshold.

    fallback:
        'cash'         — zero return
        'equal_weight' — equal-weight cross-section return (provided by caller)
    """
    vix = vix_at_sample.reindex(long_short_ret.index, method="ffill")
    mask_trade = vix > threshold
    if fallback == "cash":
        return long_short_ret.where(mask_trade, 0.0)
    elif fallback == "equal_weight":
        if eq_weight_ret is None:
            raise ValueError("eq_weight_ret required for fallback='equal_weight'")
        ew = eq_weight_ret.reindex(long_short_ret.index)
        return long_short_ret.where(mask_trade, ew)
    else:
        raise ValueError(fallback)


def evaluate_conditional_strategies(
    long_short_ret: pd.Series,
    vix_df: pd.DataFrame,
    thresholds: list[float],
    rebalance: str = "ME",
    fallback: str = "cash",
    eq_weight_ret: pd.Series | None = None,
) -> tuple[pd.DataFrame, dict[float, pd.Series]]:
    """
    Run the threshold sweep. Returns:
       summary DataFrame keyed by threshold,
       dict {threshold: monthly-return series} for downstream plotting.
    """
    vix_smp = vix_value_at(vix_df, long_short_ret.index)
    ppy = periods_per_year(rebalance)
    series_by_th = {}
    rows = []
    for th in thresholds:
        cs = conditional_strategy(
            long_short_ret, vix_smp, th,
            fallback=fallback, eq_weight_ret=eq_weight_ret,
        )
        series_by_th[th] = cs
        stats = perf_stats(cs, periods_per_year=ppy).as_dict()
        active = (vix_smp > th).reindex(cs.index, method="ffill").fillna(False)
        stats["threshold"] = th
        stats["pct_active"] = float(active.mean())
        rows.append(stats)

    # Also include the "always on" baseline for comparison
    base = perf_stats(long_short_ret, periods_per_year=ppy).as_dict()
    base["threshold"] = -np.inf
    base["pct_active"] = 1.0
    rows.append(base)

    df = pd.DataFrame(rows).set_index("threshold")[
        ["ann_return", "ann_vol", "sharpe", "max_drawdown", "calmar",
         "hit_rate", "pct_active", "n_months"]
    ].sort_index()
    df = df.rename(columns={"n_months": "n_periods"})
    return df, series_by_th


# ----------------------------------------------------------------------
# Helpers for the final combined strategy
# ----------------------------------------------------------------------
def equal_weight_period_return(fp: FactorPanel) -> pd.Series:
    """Equal-weight cross-section realised return at each rebalance date."""
    return fp.monthly_ret.mean(axis=1)
