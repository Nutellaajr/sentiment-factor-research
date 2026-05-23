"""
Module 2: Factor Builder
------------------------
Builds three monthly sentiment sub-factors per stock and a composite
z-score-blended sentiment factor.

Sub-factors (computed at each month-end T):
    1. Abnormal Volume     = mean(daily Volume in month T)
                             / mean(daily Volume over the prior 12 months ending T-1)
    2. Abnormal Volatility = std(daily ret in month T)
                             / std(daily ret over the prior 12 months ending T-1)
    3. Short-Term Return   = cumulative return during month T

Composite:
    - cross-sectionally winsorize each sub-factor at ±3 std then z-score
    - composite = equal-weighted average of the three z-scores
    - composite is z-scored again so it lives on a comparable scale

Look-ahead safety:
    The factor at month-end T uses only data up to and including month T.
    Downstream code predicts the (T → T+1) return with this factor.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .data_loader import to_wide


# ----------------------------------------------------------------------
# Daily → monthly helpers
# ----------------------------------------------------------------------
def _month_end_index(daily_index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Last trading day of each calendar month present in the index."""
    s = pd.Series(1, index=daily_index)
    return s.resample("ME").last().dropna().index


def daily_returns(prices_long: pd.DataFrame) -> pd.DataFrame:
    """Wide daily returns (date × ticker) from Adj Close."""
    px = to_wide(prices_long, "Adj Close").sort_index()
    return px.pct_change()


def monthly_returns(prices_long: pd.DataFrame) -> pd.DataFrame:
    """
    Wide monthly simple returns indexed by month-end.
    ret_t = Adj_Close_t / Adj_Close_{t-1} - 1, where t = month-end.
    """
    px = to_wide(prices_long, "Adj Close").sort_index()
    px_me = px.resample("ME").last()
    return px_me.pct_change()


# ----------------------------------------------------------------------
# Sub-factor calculations
# ----------------------------------------------------------------------
def abnormal_volume(
    prices_long: pd.DataFrame,
    lookback_months: int = 12,
) -> pd.DataFrame:
    """
    Monthly abnormal volume per ticker:
        AbnVol_t = avg_daily_volume_in_month_t
                   / avg_daily_volume_over_prior_lookback_months_excluding_t
    """
    vol = to_wide(prices_long, "Volume").sort_index()
    # average daily volume per calendar month
    m_avg = vol.resample("ME").mean()
    # rolling avg over the prior lookback months (shifted by 1 so month t is excluded)
    base = m_avg.shift(1).rolling(lookback_months, min_periods=max(3, lookback_months // 2)).mean()
    abn = m_avg / base
    return abn


def abnormal_volatility(
    prices_long: pd.DataFrame,
    lookback_months: int = 12,
) -> pd.DataFrame:
    """
    Monthly abnormal volatility per ticker:
        AbnVola_t = std(daily_ret in month t)
                    / std(daily_ret over prior lookback months ending t-1)
    """
    ret = daily_returns(prices_long)
    # std of daily returns within each calendar month
    m_std = ret.resample("ME").std()
    # baseline std of daily returns over the prior lookback months
    # (compute rolling std on the *daily* series, then sample at month-ends, then shift by 1 month)
    approx_days = int(lookback_months * 21)
    daily_lb_std = ret.rolling(approx_days, min_periods=approx_days // 2).std()
    base = daily_lb_std.resample("ME").last().shift(1)
    abn = m_std / base
    return abn


def short_term_return(prices_long: pd.DataFrame) -> pd.DataFrame:
    """Cumulative return inside each calendar month (month-end indexed)."""
    px = to_wide(prices_long, "Adj Close").sort_index()
    px_me = px.resample("ME").last()
    return px_me.pct_change()


# ----------------------------------------------------------------------
# Cross-sectional z-score with winsorization
# ----------------------------------------------------------------------
def cs_zscore(df: pd.DataFrame, winsor_std: float = 3.0) -> pd.DataFrame:
    """
    Cross-sectional standardization (row-wise: each row = one month).
    Steps per row:
        1. winsorize to ±winsor_std standard deviations (about the row mean)
        2. re-center / re-scale to z-score
    NaNs are preserved.
    """
    def _row(r: pd.Series) -> pd.Series:
        x = r.astype(float).copy()
        if x.notna().sum() < 5:
            return pd.Series(np.nan, index=r.index)
        mu, sd = x.mean(), x.std(ddof=0)
        if sd == 0 or np.isnan(sd):
            return pd.Series(np.nan, index=r.index)
        lo, hi = mu - winsor_std * sd, mu + winsor_std * sd
        x = x.clip(lower=lo, upper=hi)
        mu2, sd2 = x.mean(), x.std(ddof=0)
        if sd2 == 0:
            return pd.Series(np.nan, index=r.index)
        return (x - mu2) / sd2

    return df.apply(_row, axis=1)


# ----------------------------------------------------------------------
# Composite
# ----------------------------------------------------------------------
@dataclass
class FactorPanel:
    """
    Container for the monthly factor panel. All members are wide
    DataFrames indexed by month-end date with tickers as columns.
    """
    abn_vol: pd.DataFrame
    abn_vola: pd.DataFrame
    st_ret: pd.DataFrame
    abn_vol_z: pd.DataFrame
    abn_vola_z: pd.DataFrame
    st_ret_z: pd.DataFrame
    composite: pd.DataFrame   # already z-scored
    monthly_ret: pd.DataFrame  # forward-month return helper

    def to_long(self) -> pd.DataFrame:
        """Long form for downstream tools."""
        def _stack(df, name):
            return df.stack().rename(name).to_frame()
        out = pd.concat(
            [
                _stack(self.abn_vol,    "abn_vol"),
                _stack(self.abn_vola,   "abn_vola"),
                _stack(self.st_ret,     "st_ret"),
                _stack(self.abn_vol_z,  "abn_vol_z"),
                _stack(self.abn_vola_z, "abn_vola_z"),
                _stack(self.st_ret_z,   "st_ret_z"),
                _stack(self.composite,  "sentiment"),
                _stack(self.monthly_ret,"ret"),
            ],
            axis=1,
        )
        out.index.names = ["date", "Ticker"]
        return out.reset_index()


def build_factor_panel(
    prices_long: pd.DataFrame,
    lookback_months: int = 12,
    winsor_std: float = 3.0,
) -> FactorPanel:
    """
    End-to-end factor construction.

    Parameters
    ----------
    prices_long : long-form OHLCV DataFrame from DataLoader.load_prices()
    lookback_months : look-back window for abnormal-volume / abnormal-vola baselines
    winsor_std : winsorization threshold in cross-sectional std units

    Returns
    -------
    FactorPanel with the raw sub-factors, their z-scored versions, the composite,
    and the realised monthly returns aligned to the same month-end index.
    """
    abn_vol  = abnormal_volume(prices_long, lookback_months)
    abn_vola = abnormal_volatility(prices_long, lookback_months)
    st_ret   = short_term_return(prices_long)
    m_ret    = monthly_returns(prices_long)

    # Align all on the same month-end index and ticker columns
    idx = sorted(set(abn_vol.index) & set(abn_vola.index) & set(st_ret.index))
    cols = sorted(set(abn_vol.columns) & set(abn_vola.columns) & set(st_ret.columns))
    abn_vol  = abn_vol.reindex(index=idx, columns=cols)
    abn_vola = abn_vola.reindex(index=idx, columns=cols)
    st_ret   = st_ret.reindex(index=idx, columns=cols)
    m_ret    = m_ret.reindex(index=idx, columns=cols)

    # Cross-sectional z-scores
    z_vol  = cs_zscore(abn_vol,  winsor_std)
    z_vola = cs_zscore(abn_vola, winsor_std)
    z_ret  = cs_zscore(st_ret,   winsor_std)

    # Composite: equal-weighted mean of available z-scores per cell
    stack = pd.concat([z_vol, z_vola, z_ret], keys=["v", "s", "r"])
    composite_raw = stack.groupby(level=1).mean()  # mean across the 3 layers
    composite_raw = composite_raw.reindex(index=idx, columns=cols)
    composite = cs_zscore(composite_raw, winsor_std)

    return FactorPanel(
        abn_vol=abn_vol,
        abn_vola=abn_vola,
        st_ret=st_ret,
        abn_vol_z=z_vol,
        abn_vola_z=z_vola,
        st_ret_z=z_ret,
        composite=composite,
        monthly_ret=m_ret,
    )


# ----------------------------------------------------------------------
# Variant: factor from a custom daily lookback (used in robustness tests)
# ----------------------------------------------------------------------
def build_factor_panel_daily_window(
    prices_long: pd.DataFrame,
    window_days: int,
    baseline_multiplier: int = 6,
    winsor_std: float = 3.0,
) -> FactorPanel:
    """
    Alternative construction where the "current" period is the last `window_days`
    trading days (instead of the calendar month) and the baseline is
    `window_days * baseline_multiplier` trading days ending one window before.
    Useful for Module 4's robustness checks (e.g. 20/40/60-day windows).

    The factor is still sampled at month-ends to keep the test framework consistent.
    """
    px = to_wide(prices_long, "Adj Close").sort_index()
    vol = to_wide(prices_long, "Volume").sort_index()
    ret = px.pct_change()

    w = window_days
    base_w = window_days * baseline_multiplier
    min_base = base_w // 2

    # current-window aggregates
    cur_vol  = vol.rolling(w, min_periods=max(5, w // 2)).mean()
    cur_vola = ret.rolling(w, min_periods=max(5, w // 2)).std()
    cur_ret  = px.pct_change(w)

    # baseline-window aggregates (shifted so they don't overlap with the current window)
    base_vol  = vol.shift(w).rolling(base_w, min_periods=min_base).mean()
    base_vola = ret.shift(w).rolling(base_w, min_periods=min_base).std()

    abn_vol_d  = cur_vol / base_vol
    abn_vola_d = cur_vola / base_vola
    st_ret_d   = cur_ret

    # sample at month-ends so the downstream IC / quintile framework is unchanged
    abn_vol  = abn_vol_d.resample("ME").last()
    abn_vola = abn_vola_d.resample("ME").last()
    st_ret   = st_ret_d.resample("ME").last()
    m_ret    = px.resample("ME").last().pct_change()

    idx = sorted(set(abn_vol.index) & set(abn_vola.index) & set(st_ret.index))
    cols = sorted(set(abn_vol.columns) & set(abn_vola.columns) & set(st_ret.columns))
    abn_vol  = abn_vol.reindex(index=idx, columns=cols)
    abn_vola = abn_vola.reindex(index=idx, columns=cols)
    st_ret   = st_ret.reindex(index=idx, columns=cols)
    m_ret    = m_ret.reindex(index=idx, columns=cols)

    z_vol  = cs_zscore(abn_vol,  winsor_std)
    z_vola = cs_zscore(abn_vola, winsor_std)
    z_ret  = cs_zscore(st_ret,   winsor_std)

    stack = pd.concat([z_vol, z_vola, z_ret], keys=["v", "s", "r"])
    composite_raw = stack.groupby(level=1).mean()
    composite_raw = composite_raw.reindex(index=idx, columns=cols)
    composite = cs_zscore(composite_raw, winsor_std)

    return FactorPanel(
        abn_vol=abn_vol, abn_vola=abn_vola, st_ret=st_ret,
        abn_vol_z=z_vol, abn_vola_z=z_vola, st_ret_z=z_ret,
        composite=composite, monthly_ret=m_ret,
    )
