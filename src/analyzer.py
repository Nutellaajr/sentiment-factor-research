"""
Module 3b: Analyzer
-------------------
Information Coefficient (IC) analysis and Fama-MacBeth cross-sectional
regression utilities.

IC definition
-------------
At each month-end t, IC_t = Spearman( factor[t] , realised_return[t→t+1] )
across all stocks for which both values are observed.

We return:
    * the IC time series
    * summary statistics: mean, std, t-stat, hit rate
    * a rolling-12-month IC series for plotting
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


# ----------------------------------------------------------------------
# Information Coefficient
# ----------------------------------------------------------------------
@dataclass
class ICReport:
    ic_series: pd.Series
    mean: float
    std: float
    t_stat: float
    hit_rate: float           # fraction of months with IC > 0
    rolling_12m: pd.Series

    def summary(self) -> dict:
        return {
            "IC_mean": self.mean,
            "IC_std": self.std,
            "IC_t_stat": self.t_stat,
            "IC_hit_rate": self.hit_rate,
            "n_months": int(self.ic_series.notna().sum()),
        }


def _row_spearman(a: pd.Series, b: pd.Series) -> float:
    df = pd.concat([a, b], axis=1, keys=["x", "y"]).dropna()
    if len(df) < 10:
        return np.nan
    rho, _ = spearmanr(df["x"], df["y"])
    return rho


def information_coefficient(
    factor_wide: pd.DataFrame,
    monthly_ret_wide: pd.DataFrame,
) -> ICReport:
    """
    Compute Spearman IC of factor[t] against return[t+1] across the
    cross section at each month-end t.
    """
    fwd = monthly_ret_wide.shift(-1)
    factor, fwd = factor_wide.align(fwd, join="inner")
    ic = pd.Series(
        [_row_spearman(factor.iloc[i], fwd.iloc[i]) for i in range(len(factor))],
        index=factor.index,
        name="IC",
    )
    ic_clean = ic.dropna()
    mean = ic_clean.mean()
    std = ic_clean.std(ddof=1)
    n = len(ic_clean)
    t_stat = mean / (std / np.sqrt(n)) if (std > 0 and n > 1) else np.nan
    hit = (ic_clean > 0).mean()
    roll = ic.rolling(12, min_periods=6).mean()

    return ICReport(
        ic_series=ic,
        mean=mean,
        std=std,
        t_stat=t_stat,
        hit_rate=hit,
        rolling_12m=roll,
    )


def ic_table_for_components(
    fp,                            # FactorPanel
) -> pd.DataFrame:
    """
    Build an IC summary table comparing the composite vs the three
    sub-factors. Each row is one factor.
    """
    targets = {
        "AbnVolume":  fp.abn_vol_z,
        "AbnVolatility": fp.abn_vola_z,
        "ShortTermReturn": fp.st_ret_z,
        "Composite": fp.composite,
    }
    rows = []
    for name, fac in targets.items():
        rep = information_coefficient(fac, fp.monthly_ret)
        row = rep.summary()
        row["factor"] = name
        rows.append(row)
    return pd.DataFrame(rows).set_index("factor")[
        ["IC_mean", "IC_std", "IC_t_stat", "IC_hit_rate", "n_months"]
    ]


# ----------------------------------------------------------------------
# Fama-MacBeth regression
# ----------------------------------------------------------------------
def _ols_coef(y: np.ndarray, X: np.ndarray) -> np.ndarray | None:
    """Plain OLS coefficients with an intercept already in X."""
    try:
        b, *_ = np.linalg.lstsq(X, y, rcond=None)
        return b
    except Exception:
        return None


def fama_macbeth(
    factor_long: pd.DataFrame,
    controls: list[str],
    target_col: str = "fwd_ret",
    factor_col: str = "sentiment",
    min_obs: int = 30,
) -> pd.DataFrame:
    """
    Fama-MacBeth two-step regression.

    Input
    -----
    factor_long : long DataFrame with columns
        ['date', 'Ticker', factor_col, *controls, target_col]
        where target_col is the realised next-month return.
    controls : names of control columns (e.g. ['mkt_beta', 'size', 'mom12'])

    Returns
    -------
    DataFrame of FM coefficients with mean, t-stat, n_periods per regressor.
    """
    needed = [factor_col] + controls + [target_col]
    df = factor_long.dropna(subset=needed).copy()
    coefs = []
    dates = []
    for d, sub in df.groupby("date"):
        if len(sub) < min_obs:
            continue
        X = sub[[factor_col] + controls].values.astype(float)
        X = np.column_stack([np.ones(len(X)), X])  # intercept first
        y = sub[target_col].values.astype(float)
        b = _ols_coef(y, X)
        if b is None:
            continue
        coefs.append(b)
        dates.append(d)

    if not coefs:
        return pd.DataFrame()

    cols = ["alpha", factor_col] + controls
    coef_df = pd.DataFrame(coefs, index=pd.Index(dates, name="date"), columns=cols)

    out = pd.DataFrame({
        "mean": coef_df.mean(),
        "std": coef_df.std(ddof=1),
        "n": coef_df.count(),
    })
    out["t_stat"] = out["mean"] / (out["std"] / np.sqrt(out["n"]))
    return out[["mean", "std", "t_stat", "n"]]
