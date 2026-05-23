"""
Module 4: Robustness tests
--------------------------
Helpers that re-run the IC / quintile machinery under different conditions:

  4.1 Different look-back windows (20 / 40 / 60 daily trading days)
  4.2 In-sample vs out-of-sample split (default cutoff 2023-01-01)
  4.3 Market regime split based on SPY 200-day moving average
        - bull        : SPY > 200d MA, MA rising
        - bear        : SPY < 200d MA, MA falling
        - sideways    : everything else
  4.4 Fama-MacBeth regression controlling for market beta, size, momentum
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data_loader import to_wide
from .factor_builder import (
    FactorPanel,
    build_factor_panel,
    build_factor_panel_daily_window,
)
from .backtester import run_quintile_backtest
from .analyzer import information_coefficient, fama_macbeth


# ----------------------------------------------------------------------
# 4.1 Different look-back windows
# ----------------------------------------------------------------------
def ic_by_window(
    prices_long: pd.DataFrame,
    windows: list[int] = (20, 40, 60),
) -> pd.DataFrame:
    """
    Re-builds the composite factor for each daily look-back window and
    reports the composite-level IC summary. The baseline window is held
    at 6× the current window.
    """
    rows = []
    for w in windows:
        fp = build_factor_panel_daily_window(prices_long, window_days=w)
        rep = information_coefficient(fp.composite, fp.monthly_ret)
        row = rep.summary()
        row["window_days"] = w
        rows.append(row)
    return pd.DataFrame(rows).set_index("window_days")[
        ["IC_mean", "IC_std", "IC_t_stat", "IC_hit_rate", "n_months"]
    ]


# ----------------------------------------------------------------------
# 4.2 In-sample / out-of-sample
# ----------------------------------------------------------------------
def split_panel(fp: FactorPanel, cutoff: str) -> tuple[FactorPanel, FactorPanel]:
    """Return (in-sample, out-of-sample) factor panels split at `cutoff`."""
    cutoff = pd.Timestamp(cutoff)
    def slc(df):
        return df.loc[df.index < cutoff], df.loc[df.index >= cutoff]
    abv_in, abv_out = slc(fp.abn_vol)
    avo_in, avo_out = slc(fp.abn_vola)
    str_in, str_out = slc(fp.st_ret)
    zv_in, zv_out = slc(fp.abn_vol_z)
    za_in, za_out = slc(fp.abn_vola_z)
    zs_in, zs_out = slc(fp.st_ret_z)
    cp_in, cp_out = slc(fp.composite)
    mr_in, mr_out = slc(fp.monthly_ret)

    return (
        FactorPanel(abv_in, avo_in, str_in, zv_in, za_in, zs_in, cp_in, mr_in),
        FactorPanel(abv_out, avo_out, str_out, zv_out, za_out, zs_out, cp_out, mr_out),
    )


def is_oos_report(fp: FactorPanel, cutoff: str = "2023-01-01") -> dict:
    """
    IC + quintile stats for the in-sample and out-of-sample halves.
    """
    is_fp, oos_fp = split_panel(fp, cutoff)
    out = {}
    for label, panel in [("in_sample", is_fp), ("out_of_sample", oos_fp)]:
        ic = information_coefficient(panel.composite, panel.monthly_ret)
        bt = run_quintile_backtest(panel.composite, panel.monthly_ret)
        out[label] = {
            "ic_summary": ic.summary(),
            "bucket_returns": bt["bucket_returns"],
            "stats": bt["stats"],
            "avg_monthly_return": bt["avg_monthly_return"],
            "nav": bt["nav"],
        }
    return out


# ----------------------------------------------------------------------
# 4.3 Market-regime classification (SPY 200-day moving average)
# ----------------------------------------------------------------------
def classify_regimes(spy_df: pd.DataFrame, ma_window: int = 200) -> pd.Series:
    """
    Classify each trading day as 'bull' / 'bear' / 'sideways' based on
    SPY vs its 200-day moving average and the slope of that MA.
    """
    s = spy_df.set_index("date")["Adj Close"].astype(float).sort_index()
    ma = s.rolling(ma_window, min_periods=ma_window // 2).mean()
    ma_slope = ma.diff(20)  # 20-day change in the MA
    regime = pd.Series("sideways", index=s.index)
    regime[(s > ma) & (ma_slope > 0)] = "bull"
    regime[(s < ma) & (ma_slope < 0)] = "bear"
    return regime


def monthly_regime(daily_regime: pd.Series) -> pd.Series:
    """
    For each month-end, take the regime that dominates (mode) during
    that month. Returned series indexed by month-end.
    """
    df = daily_regime.to_frame("regime")
    # mode per calendar month
    def _mode(g: pd.Series) -> str:
        m = g.mode()
        return m.iloc[0] if len(m) else "sideways"
    return df.groupby(pd.Grouper(freq="ME"))["regime"].apply(_mode)


def ic_by_regime(fp: FactorPanel, spy_df: pd.DataFrame) -> pd.DataFrame:
    """
    Report IC summary on the composite factor restricted to bull / bear /
    sideways months.
    """
    reg = monthly_regime(classify_regimes(spy_df))
    # align month-ends
    common = fp.composite.index.intersection(reg.index)
    reg = reg.reindex(common)

    # Compute IC on the full series once, then slice by regime, so the
    # next-month return is always available even at regime boundaries.
    full_ic = information_coefficient(fp.composite, fp.monthly_ret).ic_series

    rows = []
    for name in ["bull", "sideways", "bear"]:
        dates = reg[reg == name].index
        ic_sub = full_ic.reindex(dates).dropna()
        if len(ic_sub) < 6:
            rows.append({
                "regime": name, "IC_mean": np.nan, "IC_std": np.nan,
                "IC_t_stat": np.nan, "IC_hit_rate": np.nan, "n_months": int(len(ic_sub)),
            })
            continue
        mean = ic_sub.mean()
        std = ic_sub.std(ddof=1)
        n = len(ic_sub)
        rows.append({
            "regime": name,
            "IC_mean": mean,
            "IC_std": std,
            "IC_t_stat": mean / (std / np.sqrt(n)) if std > 0 else np.nan,
            "IC_hit_rate": (ic_sub > 0).mean(),
            "n_months": int(n),
        })
    return pd.DataFrame(rows).set_index("regime")[
        ["IC_mean", "IC_std", "IC_t_stat", "IC_hit_rate", "n_months"]
    ]


# ----------------------------------------------------------------------
# 4.4 Fama-MacBeth controlling for market beta, size, momentum
# ----------------------------------------------------------------------
def build_control_panel(
    prices_long: pd.DataFrame,
    spy_df: pd.DataFrame,
    beta_window_days: int = 252,
) -> pd.DataFrame:
    """
    Compute monthly per-stock control variables:

        * mkt_beta : rolling 252-day OLS beta of stock returns on SPY returns
        * size     : log of (latest price × shares-outstanding-proxy) — since
                     we don't have shares outstanding, we use log(price * 21-day
                     average volume) as a tradeable-value proxy. This isn't a
                     proper market-cap but works as a relative size control.
        * mom12    : trailing 12-1 month return (skip the most recent month
                     to avoid contaminating the regression with the ST-return
                     sub-factor)

    Returns
    -------
    Long DataFrame indexed by (date, Ticker) with columns
        ['mkt_beta', 'size', 'mom12'].
    """
    px = to_wide(prices_long, "Adj Close").sort_index()
    vol = to_wide(prices_long, "Volume").sort_index()
    ret = px.pct_change()

    spy = spy_df.set_index("date")["Adj Close"].astype(float).sort_index()
    spy_ret = spy.pct_change().reindex(ret.index)

    # rolling beta = cov(stock, spy) / var(spy)
    cov = ret.rolling(beta_window_days, min_periods=beta_window_days // 2).cov(spy_ret)
    var = spy_ret.rolling(beta_window_days, min_periods=beta_window_days // 2).var()
    beta = cov.div(var, axis=0)

    # 21-day average traded value (price × volume), used as size proxy
    traded_value = (px * vol).rolling(21, min_periods=10).mean()
    size = np.log(traded_value.replace(0, np.nan))

    # 12-1 momentum: cumulative return from t-12m to t-1m, in months
    px_me = px.resample("ME").last()
    mom12 = (px_me.shift(1) / px_me.shift(12)) - 1

    # sample beta/size at month-end and align
    beta_me = beta.resample("ME").last()
    size_me = size.resample("ME").last()

    idx = sorted(set(beta_me.index) & set(size_me.index) & set(mom12.index))
    cols = sorted(set(beta_me.columns) & set(size_me.columns) & set(mom12.columns))
    beta_me = beta_me.reindex(index=idx, columns=cols)
    size_me = size_me.reindex(index=idx, columns=cols)
    mom12 = mom12.reindex(index=idx, columns=cols)

    def _long(df, name):
        return df.stack().rename(name).to_frame()

    long = pd.concat(
        [_long(beta_me, "mkt_beta"), _long(size_me, "size"), _long(mom12, "mom12")],
        axis=1,
    )
    long.index.names = ["date", "Ticker"]
    return long.reset_index()


def fama_macbeth_with_controls(
    fp: FactorPanel,
    prices_long: pd.DataFrame,
    spy_df: pd.DataFrame,
    min_obs: int = 30,
) -> pd.DataFrame:
    """
    Build the joint panel (sentiment + controls + forward return) and run
    Fama-MacBeth.
    """
    factor_long = fp.to_long()[["date", "Ticker", "sentiment", "ret"]].copy()
    # forward return: next-month realised return for each (date, Ticker)
    factor_long = factor_long.sort_values(["Ticker", "date"])
    factor_long["fwd_ret"] = factor_long.groupby("Ticker")["ret"].shift(-1)

    controls = build_control_panel(prices_long, spy_df)
    merged = factor_long.merge(controls, on=["date", "Ticker"], how="left")

    return fama_macbeth(
        merged,
        controls=["mkt_beta", "size", "mom12"],
        target_col="fwd_ret",
        factor_col="sentiment",
        min_obs=min_obs,
    )
