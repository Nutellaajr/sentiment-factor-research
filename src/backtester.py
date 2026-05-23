"""
Module 3a: Backtester
---------------------
Quintile backtest and long-short portfolio construction.

Given a wide month-end factor (date × ticker) and a wide month-end
return panel (date × ticker), this module:

  * sorts the cross section each month into N quantile buckets;
  * forms the next-month equal-weighted return per bucket;
  * builds the long-short (Q1 - QN) series; and
  * computes standard portfolio statistics.

Notes on look-ahead
-------------------
We align factor[t] with monthly_ret[t+1]. The factor sample at month-end
t uses only information available at t, so this is a clean one-step-ahead
prediction.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


# ----------------------------------------------------------------------
# Quintile assignment
# ----------------------------------------------------------------------
def quantile_buckets(factor_wide: pd.DataFrame, n_quantiles: int = 5) -> pd.DataFrame:
    """
    Return a wide DataFrame the same shape as `factor_wide` whose entries
    are integer bucket ids in [1, n_quantiles], or NaN where the factor
    is NaN. Bucket 1 = lowest factor value; bucket n_quantiles = highest.
    """
    def _row(r: pd.Series) -> pd.Series:
        x = r.dropna()
        if len(x) < n_quantiles * 2:
            return pd.Series(np.nan, index=r.index)
        try:
            q = pd.qcut(x, n_quantiles, labels=False, duplicates="drop") + 1
        except ValueError:
            return pd.Series(np.nan, index=r.index)
        return q.reindex(r.index)
    return factor_wide.apply(_row, axis=1)


def quantile_returns(
    factor_wide: pd.DataFrame,
    fwd_ret_wide: pd.DataFrame,
    n_quantiles: int = 5,
) -> pd.DataFrame:
    """
    For each date t and bucket b, compute the equal-weighted return over
    the next month using stocks assigned to bucket b at t.

    Returns a DataFrame indexed by month-end date with columns
    ["Q1", ..., "Qn", "LongShort"], where LongShort = Q1 - Qn (consistent
    with the hypothesis that low-sentiment stocks outperform).
    """
    factor, fwd = factor_wide.align(fwd_ret_wide, join="inner")
    buckets = quantile_buckets(factor, n_quantiles)

    out = {}
    for q in range(1, n_quantiles + 1):
        mask = buckets == q
        # equal-weighted average of forward returns in each bucket
        out[f"Q{q}"] = fwd.where(mask).mean(axis=1)
    df = pd.DataFrame(out)
    df["LongShort"] = df[f"Q1"] - df[f"Q{n_quantiles}"]
    return df


# ----------------------------------------------------------------------
# Portfolio statistics
# ----------------------------------------------------------------------
@dataclass
class PerfStats:
    ann_return: float
    ann_vol: float
    sharpe: float
    max_drawdown: float
    calmar: float
    hit_rate: float
    n_months: int

    def as_dict(self) -> dict:
        return {
            "ann_return": self.ann_return,
            "ann_vol": self.ann_vol,
            "sharpe": self.sharpe,
            "max_drawdown": self.max_drawdown,
            "calmar": self.calmar,
            "hit_rate": self.hit_rate,
            "n_months": self.n_months,
        }


def perf_stats(monthly_ret: pd.Series, periods_per_year: int = 12) -> PerfStats:
    """Annualised stats from a monthly return series."""
    r = monthly_ret.dropna()
    if len(r) == 0:
        return PerfStats(np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, 0)

    ann_ret = (1 + r).prod() ** (periods_per_year / len(r)) - 1
    ann_vol = r.std(ddof=0) * np.sqrt(periods_per_year)
    sharpe  = ann_ret / ann_vol if ann_vol > 0 else np.nan
    nav     = (1 + r).cumprod()
    dd      = (nav / nav.cummax() - 1).min()
    calmar  = ann_ret / abs(dd) if dd < 0 else np.nan
    hit     = (r > 0).mean()

    return PerfStats(
        ann_return=ann_ret,
        ann_vol=ann_vol,
        sharpe=sharpe,
        max_drawdown=dd,
        calmar=calmar,
        hit_rate=hit,
        n_months=len(r),
    )


def nav_curves(monthly_ret_df: pd.DataFrame) -> pd.DataFrame:
    """Convert monthly returns to cumulative-NAV curves starting at 1.0."""
    return (1 + monthly_ret_df.fillna(0)).cumprod()


# ----------------------------------------------------------------------
# Convenience wrapper
# ----------------------------------------------------------------------
def run_quintile_backtest(
    factor_wide: pd.DataFrame,
    monthly_ret_wide: pd.DataFrame,
    n_quantiles: int = 5,
) -> dict:
    """
    Pipeline: aligns factor[t] with ret[t+1], runs the quintile bucketing,
    and returns:
        {
          'bucket_returns': DataFrame (Q1..Qn, LongShort) monthly,
          'nav': DataFrame of NAV curves,
          'stats': DataFrame of stats per column,
          'avg_monthly_return': Series of mean monthly return per bucket,
        }
    """
    # Forward-shift the return panel so ret_panel.loc[t] = realised return from t to t+1
    fwd = monthly_ret_wide.shift(-1)
    bucket_ret = quantile_returns(factor_wide, fwd, n_quantiles=n_quantiles)
    nav = nav_curves(bucket_ret)
    stats = pd.DataFrame(
        {c: perf_stats(bucket_ret[c]).as_dict() for c in bucket_ret.columns}
    ).T
    avg_monthly = bucket_ret.mean()
    return {
        "bucket_returns": bucket_ret,
        "nav": nav,
        "stats": stats,
        "avg_monthly_return": avg_monthly,
    }
