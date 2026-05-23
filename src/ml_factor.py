"""
Optimization v3 — ML factor combination
---------------------------------------
Non-linear blends of the three sentiment sub-factors:

  * LightGBM regression on a 9-feature panel
    (3 z-scores + 3 pairwise products + 3 absolute z-scores) trained with
    an expanding-window walk-forward scheme and a 1-month purge gap.
  * A model-free "resonance" signal that flips on only when at least two
    of three sub-factors agree on the cross-sectional extreme.
  * Single-component IC + SHAP feature attribution.

Critical to this module: ML models overfit financial data easily, so
every report function returns IS *and* OOS metrics so the user can
inspect whether the lift survives out-of-sample (>= 2023-01-01).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

try:
    import lightgbm as lgb
    HAVE_LGBM = True
except ImportError:  # pragma: no cover
    HAVE_LGBM = False

try:
    import shap
    HAVE_SHAP = True
except ImportError:  # pragma: no cover
    HAVE_SHAP = False

from .factor_builder import FactorPanel
from .analyzer import information_coefficient


FEATURE_COLS = [
    "z_vol", "z_vola", "z_ret",
    "z_vol_x_z_vola", "z_vol_x_z_ret", "z_vola_x_z_ret",
    "abs_z_vol", "abs_z_vola", "abs_z_ret",
]

LGBM_PARAMS = dict(
    max_depth=3,
    num_leaves=8,           # 2^max_depth
    n_estimators=100,
    learning_rate=0.05,
    min_child_samples=50,
    subsample=0.7,
    subsample_freq=1,
    colsample_bytree=0.7,
    reg_alpha=0.1,
    reg_lambda=1.0,
    random_state=42,
    verbose=-1,
)


# ----------------------------------------------------------------------
# Feature engineering
# ----------------------------------------------------------------------
def build_feature_panel(fp: FactorPanel) -> pd.DataFrame:
    """
    Turn the 5-day FactorPanel into a long DataFrame indexed by (date, Ticker)
    with the 9 ML features, the realised forward return, and a cross-sectional
    forward-return rank percentile in [0, 1].

    Returns a tidy frame with columns:
        date, Ticker,
        z_vol, z_vola, z_ret,
        z_vol_x_z_vola, z_vol_x_z_ret, z_vola_x_z_ret,
        abs_z_vol, abs_z_vola, abs_z_ret,
        fwd_ret, fwd_rank
    """
    z_vol  = fp.abn_vol_z
    z_vola = fp.abn_vola_z
    z_ret  = fp.st_ret_z
    ret    = fp.monthly_ret

    # Forward return: factor at t predicts return from t -> t+1
    fwd_ret = ret.shift(-1)

    # Cross-sectional rank in [0, 1] per row (NaN-safe)
    fwd_rank = fwd_ret.rank(axis=1, pct=True)

    def _long(df, name):
        return df.stack().rename(name).to_frame()

    parts = [
        _long(z_vol,  "z_vol"),
        _long(z_vola, "z_vola"),
        _long(z_ret,  "z_ret"),
        _long(fwd_ret,  "fwd_ret"),
        _long(fwd_rank, "fwd_rank"),
    ]
    long = pd.concat(parts, axis=1)
    long.index.names = ["date", "Ticker"]
    long = long.reset_index()

    # Interaction + abs features
    long["z_vol_x_z_vola"]  = long["z_vol"]  * long["z_vola"]
    long["z_vol_x_z_ret"]   = long["z_vol"]  * long["z_ret"]
    long["z_vola_x_z_ret"]  = long["z_vola"] * long["z_ret"]
    long["abs_z_vol"]   = long["z_vol"].abs()
    long["abs_z_vola"]  = long["z_vola"].abs()
    long["abs_z_ret"]   = long["z_ret"].abs()

    return long


# ----------------------------------------------------------------------
# Walk-forward training
# ----------------------------------------------------------------------
@dataclass
class WalkForwardResult:
    ml_factor_wide: pd.DataFrame              # date x ticker, predicted score
    importance_by_date: pd.DataFrame          # date x feature, gain importance
    final_model: object                       # last-trained model (for SHAP)
    train_sizes: pd.Series                    # rows used in each training fit


def walk_forward_predict(
    feature_panel: pd.DataFrame,
    feature_cols: list[str] = None,
    target_col: str = "fwd_rank",
    min_train_months: int = 24,
    purge_months: int = 1,
    params: dict = None,
) -> WalkForwardResult:
    """
    Expanding-window walk-forward training.

    At each prediction date T:
        * Training data uses (feature[t], target[t]) pairs for t <= T - purge_months - 1
          (so the latest training target month is purge_months before the prediction target).
          target[t] = fwd_rank from t -> t+1, which is observable at t+1.
        * Predict the model on features[T] to get the ML factor for date T.

    Requires `min_train_months` unique training feature-dates before the
    first prediction is emitted.
    """
    if not HAVE_LGBM:
        raise ImportError("lightgbm is not installed; pip install lightgbm")

    if feature_cols is None:
        feature_cols = FEATURE_COLS
    params = dict(LGBM_PARAMS, **(params or {}))

    df = feature_panel.dropna(subset=feature_cols + [target_col]).copy()
    if df.empty:
        raise ValueError("No usable rows after dropping NaNs in features/target")

    all_dates = pd.DatetimeIndex(sorted(df["date"].unique()))
    n = len(all_dates)
    first_pred_idx = min_train_months + purge_months
    if first_pred_idx >= n:
        raise ValueError(f"Not enough dates ({n}) for min_train_months={min_train_months}"
                         f" + purge_months={purge_months}")

    preds_by_date = {}
    importance_by_date = {}
    train_sizes = {}
    last_model = None

    for i in range(first_pred_idx, n):
        predict_date = all_dates[i]
        train_cutoff = all_dates[i - 1 - purge_months]

        train = df[df["date"] <= train_cutoff]
        # also drop the unobserved targets at the most recent train date
        train = train.dropna(subset=[target_col])
        if len(train) < 500:
            continue

        X_train = train[feature_cols].values
        y_train = train[target_col].values

        model = lgb.LGBMRegressor(**params)
        model.fit(X_train, y_train)

        # Predict at the current date
        pred_df = df[df["date"] == predict_date].copy()
        if pred_df.empty:
            continue
        pred_df["ml_score"] = model.predict(pred_df[feature_cols].values)
        preds_by_date[predict_date] = pred_df.set_index("Ticker")["ml_score"]

        # importance (gain) for this fit
        importance_by_date[predict_date] = pd.Series(
            model.booster_.feature_importance(importance_type="gain"),
            index=feature_cols,
        )
        train_sizes[predict_date] = len(train)
        last_model = model

    if not preds_by_date:
        raise RuntimeError("walk_forward_predict produced no predictions")

    ml_factor = pd.DataFrame(preds_by_date).T.sort_index()
    ml_factor.index.name = "date"
    imp = pd.DataFrame(importance_by_date).T.sort_index()
    imp.index.name = "date"
    sizes = pd.Series(train_sizes).sort_index()
    sizes.index.name = "date"

    return WalkForwardResult(
        ml_factor_wide=ml_factor,
        importance_by_date=imp,
        final_model=last_model,
        train_sizes=sizes,
    )


# ----------------------------------------------------------------------
# Resonance signal
# ----------------------------------------------------------------------
def resonance_signal(
    fp: FactorPanel,
    tail_pct: float = 0.20,
) -> dict[str, pd.DataFrame]:
    """
    For each (date, ticker) and each of the three z-scored sub-factors,
    mark whether the value is in the top `tail_pct` or bottom `tail_pct`
    of the cross section.

    Returns a dict:
        'count_top'   : how many of the 3 are in the top tail (high-sentiment)
        'count_bot'   : how many are in the bottom tail (low-sentiment)
        'score'       : count_top - count_bot, range [-3, +3]
                        (higher = more bearish under the reversal hypothesis,
                         negative = more bullish, so use as a sentiment factor)
        'trade_long'  : bool wide DF, True where count_bot >= 2 (buy)
        'trade_short' : bool wide DF, True where count_top >= 2 (sell)
    """
    parts = {"z_vol": fp.abn_vol_z, "z_vola": fp.abn_vola_z, "z_ret": fp.st_ret_z}

    def _row_tail(r: pd.Series, which: str) -> pd.Series:
        x = r.dropna()
        if len(x) < 10:
            return pd.Series(False, index=r.index)
        if which == "top":
            cutoff = x.quantile(1 - tail_pct)
            return (r >= cutoff) & r.notna()
        else:
            cutoff = x.quantile(tail_pct)
            return (r <= cutoff) & r.notna()

    top_flags = {k: df.apply(lambda r: _row_tail(r, "top"), axis=1) for k, df in parts.items()}
    bot_flags = {k: df.apply(lambda r: _row_tail(r, "bot"), axis=1) for k, df in parts.items()}

    count_top = sum(top_flags.values()).astype(float)
    count_bot = sum(bot_flags.values()).astype(float)
    # mask where any of the three was NaN
    mask = parts["z_vol"].isna() | parts["z_vola"].isna() | parts["z_ret"].isna()
    count_top = count_top.where(~mask)
    count_bot = count_bot.where(~mask)

    score = count_top - count_bot  # high sentiment - low sentiment
    return {
        "count_top": count_top,
        "count_bot": count_bot,
        "score":     score,
        "trade_long":  count_bot >= 2,
        "trade_short": count_top >= 2,
    }


def resonance_signal_n(
    component_dict: dict[str, pd.DataFrame],
    tail_pct: float = 0.20,
) -> dict[str, pd.DataFrame]:
    """
    Generalised resonance signal for an arbitrary number of components.

    component_dict : {name: wide DataFrame (month_end x ticker, z-scored)}
        Each component should follow the "high = bearish" convention used by
        the rest of the framework.

    Returns the same dict shape as `resonance_signal`:
        count_top, count_bot, score, trade_long, trade_short
    `score`  = count_top - count_bot  (high = bearish)
    `trade_long`  : True where count_bot >= 2
    `trade_short` : True where count_top >= 2
    """
    if not component_dict:
        raise ValueError("component_dict cannot be empty")

    def _row_tail(r: pd.Series, which: str) -> pd.Series:
        x = r.dropna()
        if len(x) < 10:
            return pd.Series(False, index=r.index)
        cutoff = x.quantile(1 - tail_pct) if which == "top" else x.quantile(tail_pct)
        if which == "top":
            return (r >= cutoff) & r.notna()
        return (r <= cutoff) & r.notna()

    # Common index/columns
    idx = sorted(set.intersection(*[set(df.index) for df in component_dict.values()]))
    cols = sorted(set.intersection(*[set(df.columns) for df in component_dict.values()]))
    aligned = {name: df.reindex(index=idx, columns=cols)
               for name, df in component_dict.items()}

    top_flags = {n: df.apply(lambda r: _row_tail(r, "top"), axis=1) for n, df in aligned.items()}
    bot_flags = {n: df.apply(lambda r: _row_tail(r, "bot"), axis=1) for n, df in aligned.items()}

    count_top = sum(top_flags.values()).astype(float)
    count_bot = sum(bot_flags.values()).astype(float)
    # mask where any aligned component was NaN
    any_nan = None
    for df in aligned.values():
        m = df.isna()
        any_nan = m if any_nan is None else (any_nan | m)
    count_top = count_top.where(~any_nan)
    count_bot = count_bot.where(~any_nan)

    return {
        "count_top": count_top,
        "count_bot": count_bot,
        "score":     count_top - count_bot,
        "trade_long":  count_bot >= 2,
        "trade_short": count_top >= 2,
        "n_components": len(component_dict),
    }


def resonance_long_short_with_threshold(
    res: dict,
    monthly_ret: pd.DataFrame,
    long_threshold: int = 2,
    short_threshold: int = 2,
) -> pd.Series:
    """
    Generalised version of `resonance_long_short_returns` with configurable
    thresholds (so we can test ≥2, ≥3, ≥4 of 4 separately).
    """
    fwd = monthly_ret.shift(-1)
    lng = res["count_bot"] >= long_threshold
    srt = res["count_top"] >= short_threshold
    fwd, lng = fwd.align(lng, join="inner")
    _,   srt = fwd.align(srt, join="inner")
    long_ret  = fwd.where(lng).mean(axis=1)
    short_ret = fwd.where(srt).mean(axis=1)
    return (long_ret - short_ret).rename(
        f"ResonanceLS_{long_threshold}of{res.get('n_components','N')}"
    )


def resonance_long_short_returns(
    res: dict[str, pd.DataFrame],
    monthly_ret: pd.DataFrame,
) -> pd.Series:
    """
    Equal-weight long the trade_long mask, short the trade_short mask,
    using the next-month realized return.
    Returns a monthly long-short return series.
    """
    fwd = monthly_ret.shift(-1)
    fwd, lng = fwd.align(res["trade_long"], join="inner")
    _,   srt = fwd.align(res["trade_short"], join="inner")

    long_ret  = fwd.where(lng).mean(axis=1)
    short_ret = fwd.where(srt).mean(axis=1)
    return (long_ret - short_ret).rename("ResonanceLS")


# ----------------------------------------------------------------------
# Single-component IC
# ----------------------------------------------------------------------
def single_component_ic_table(fp: FactorPanel) -> pd.DataFrame:
    """IC summary for each of the three z-scored sub-factors (5-day window)."""
    factors = {
        "AbnVolume_z":       fp.abn_vol_z,
        "AbnVolatility_z":   fp.abn_vola_z,
        "ShortTermReturn_z": fp.st_ret_z,
    }
    rows = []
    for name, f in factors.items():
        rep = information_coefficient(f, fp.monthly_ret)
        row = rep.summary()
        row["factor"] = name
        rows.append(row)
    return (pd.DataFrame(rows)
            .set_index("factor")[["IC_mean", "IC_std", "IC_t_stat",
                                  "IC_hit_rate", "n_months"]])


# ----------------------------------------------------------------------
# SHAP helper
# ----------------------------------------------------------------------
def shap_values_for_model(model, X_sample: np.ndarray) -> np.ndarray | None:
    """
    Compute SHAP values for a LightGBM model. Returns the (n_samples,
    n_features) array, or None if SHAP isn't available.
    """
    if not HAVE_SHAP:
        return None
    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(X_sample)
    # LightGBM regression: TreeExplainer returns a 2-D array
    if isinstance(sv, list):
        sv = sv[0]
    return sv


# ----------------------------------------------------------------------
# IS / OOS split helper
# ----------------------------------------------------------------------
def split_is_oos(series_or_df, cutoff: str = "2023-01-01"):
    cutoff = pd.Timestamp(cutoff)
    return (series_or_df.loc[series_or_df.index < cutoff],
            series_or_df.loc[series_or_df.index >= cutoff])
