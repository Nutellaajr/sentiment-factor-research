# Sentiment Factor Research

> Investigating price-behavior-based sentiment as a cross-sectional equity factor in the S&P 500

A four-version research progression — from a baseline linear composite to a model-free
"resonance" filter and an NLP overlay — built from scratch in Python on free data.
Every claim in the report is reproducible from the notebook with one `Run All`.

---

## 📊 Motivation

The study started from a personal trading observation: during the late-2024 fear
period investors over-discounted bad news and good names traded too cheap, and during
the April 2025 greed period the opposite happened. Both are classic *sentiment reversal*
setups — overheated quotes mean-revert; oversold quotes mean-revert.

The core question this project asks at the **single-stock cross-section** level:

> **Hypothesis.** Stocks whose recent trading behavior shows the fingerprints of
> elevated sentiment (volume surge + volatility surge + price surge) earn *lower*
> returns next month, and stocks at the opposite extreme earn *higher* returns.

If true, sorting stocks by a composite sentiment score should produce a monotone
decline in next-month returns from Q1 (cold) to Q5 (hot), and a long-short Q1−Q5
portfolio should earn positive alpha.

---

## 🔬 Factor Construction

Three price-behavior sub-factors computed at each month-end, on a configurable
look-back window (default **5 trading days**, with a fixed 252-day baseline):

| Sub-factor | Definition | Economic story |
|---|---|---|
| **AbnVolume**     | mean daily volume in window / mean daily volume over prior 252d | trading frenzy ⇒ sentiment heat |
| **AbnVolatility** | std daily return in window / std daily return over prior 252d  | dispersion spike ⇒ disagreement |
| **ShortTermReturn** | cumulative return in window                                  | recent price momentum (or over-extension) |

Each sub-factor is **winsorized at ±3σ cross-sectionally**, then **z-scored per
month**. The composite is the equal-weighted mean of the three z-scores, re-z-scored
to keep the scale comparable. The composite is the dependent variable for every IC
and quintile test below.

Strict look-ahead safety: factor at month-end *T* uses only data through *T*;
the IC and backtest predict the realized return over *T → T+1*.

---

## 📈 Key Findings

The project ran four versions, each opening with a sharp question:

### V1 — Baseline (the canonical 12-month construction)

- Composite IC = **−0.011**, t = **−1.05**, hit rate 47 %
- Weak but *correctly signed* signal (negative IC ≡ reversal hypothesis)
- Long-short Sharpe near zero — *signal exists but is too weak to harvest as-is*

### V2 — Window optimization + VIX switch

- **Shrinking the look-back from 12m to 5 trading days is the real win.**
  Composite IC moves to **−0.018, t = −1.72**, long-short Sharpe **0.55**.
- Bi-weekly rebalancing is uniformly worse than monthly across every window.
- Conditional IC inside high-VIX months is twice as strong (IC = −0.033 at VIX > 25),
  but the cash-fallback gate **hurts** the strategy (Sharpe drops to 0.17–0.26) —
  the factor needs the low-VIX months too.

### V3 — Machine learning + Resonance signal

- **LightGBM did *not* help.** A conservative tree model (max_depth = 3, 24-month
  expanding training, 1-month purge) trained on 9 features (3 z-scores + 3 products
  + 3 abs values) produces **in-sample Sharpe 0.06** and **OOS Sharpe 0.95** —
  statistically indistinguishable from the equal-weight composite OOS, and noticeably
  *worse* in-sample. SHAP confirms gain is spread roughly evenly across features;
  the model is not finding stable non-linear structure.
- **The model-free Resonance signal is the headline result.** Trade only stocks
  where **≥ 2 of the 3 sub-factors agree on the cross-sectional 20 % tail**:
  OOS Sharpe **1.66**, annualized **+13.2 %**, max DD **−5.9 %**. The signal lives
  in the *joint tail behavior* of the sub-factors, not in their linear sum.

### V4 — NLP sentiment (Finviz headlines + VADER)

- News-VADER is **independent of all three price factors** (|ρ| ≤ 0.07 in the
  4×4 cross-sectional correlation matrix). The text source is *genuinely new
  information*, not a re-packaging of volume/volatility/price.
- The window 2025-08 → 2026-05 turns out to be a **regime-flip for the reversal
  hypothesis** — every reversal-style factor lost money here, while the composite
  IC is *positive* and significant (+0.05, t = +2.77). Momentum has been winning.
- In that regime, **adding news as a 4th gate visibly softens the damage**:
  3-of-3 ≥ 2 gives Sharpe **−2.11**; 4-of-4 ≥ 2 gives Sharpe **−0.12**;
  4-of-4 ≥ 3 gives Sharpe **+0.95** — but on only 7 months of active trading.
  Encouraging, not significant. Consistent with the *personal trading observation*
  that the same factor flips sign across regimes.

### Headline summary

| Strategy | Window covered | IC mean | IC t-stat | LS Sharpe | Ann. return | Max DD |
|---|---|---:|---:|---:|---:|---:|
| V1 — composite, 12m window     | 2015-2025 | **−0.011** | −1.05 |  0.00 |  +0.3 % | n/a |
| V2 — composite, 5d window      | 2015-2025 | **−0.018** | **−1.72** | **0.55** |  +4.8 % | −17.0 % |
| V3 — Resonance ≥ 2 of 3, OOS   | 2023-2025 | n/a   | n/a   | **1.66** | **+13.2 %** | **−5.9 %** |
| V3 — Resonance ≥ 2 of 3, full  | 2017-2026 | n/a   | n/a   |  0.58 |  +5.2 % | −16.3 % |
| V4 — Resonance ≥ 3 of 4, NLP   | 2025-2026 | n/a   | n/a   |  0.95 | +17.1 % | −10.8 % (7 mo) |
| LightGBM ML factor (OOS)       | 2023-2025 | −0.010 | −0.56 |  0.95 |  +6.2 % |  −4.7 % |
| SPY benchmark                  | 2015-2025 | n/a   | n/a   |  0.62 | +11.1 % | −24.0 % |

---

## 🔧 Methodology

* **Universe.** Current S&P 500 constituents from Wikipedia (~503 names; aware of
  the survivorship bias — see Notes & caveats below).
* **Data.** Daily OHLCV from yfinance, 2015-01-01 → 2026-05 (latest), cached to
  parquet. SPY and ^VIX downloaded for benchmarking and regime classification.
* **IC analysis.** Spearman rank correlation between factor[T] and realized
  return[T → T+1], computed cross-sectionally each month, then summarized as
  mean / std / t-stat / hit rate over the time series.
* **Quintile portfolios.** Equal-weighted Q1–Q5 sort each month, with the
  long-short Q1−Q5 spread used as the headline strategy series.
* **Fama-MacBeth regression.** Two-step cross-sectional regression of next-month
  returns on `sentiment + mkt_beta + size + 12-1 momentum` to verify the factor
  isn't a re-packaging of canonical risk factors.
* **Robustness battery.** In-sample/out-of-sample split at 2023-01-01,
  bull/bear/sideways regime split using SPY's 200-day MA and slope, and a window
  sensitivity sweep over {5, 10, 15, 20} trading days × {monthly, bi-weekly} rebalance.

---

## 💡 Conclusions

1. **The reversal hypothesis is weakly supported** at the single-stock cross-
   section — IC t-stats land in the −1 to −2 range, *correctly signed* but not
   far enough below zero to be a single-leg winner.
2. **The actionable signal lives in the *joint tail*, not in the linear sum.**
   The model-free Resonance ≥ 2 / 3 filter delivers the best OOS Sharpe of the
   study (1.66) and the smallest drawdown (−5.9 %) — without any training.
3. **Machine learning did not help in this setting.** LightGBM with conservative
   regularization and strict purge produces a flat in-sample signal; the OOS
   bounce matches a much simpler benchmark. The target (one-month return rank)
   is too noisy for non-linear blending of three features to add value.
4. **The factor is regime-switching.** The 2025-08 → 2026-05 window flipped the
   IC sign — reversal became momentum. A real production strategy needs a
   regime detector layered on top.
5. **Pure price-behavior is too indirect a proxy for sentiment.** Adding even a
   crude NLP overlay (Finviz + VADER) softened the regime-flip damage and
   showed up as independent information in the correlation matrix — a hint that
   investing in a proper text source + finance-tuned LM is the highest-leverage
   next step.

---

## 🚀 Future Work

* **Regime-adaptive overlay.** Layer an HMM or a rolling-IC-sign detector to
  switch between reversal mode and momentum mode rather than running one direction
  blindly.
* **Better sentiment data.** Paid news (Bloomberg / Reuters) gives multi-year
  history with consistent coverage; FinBERT on a GPU lifts the IC magnitude
  beyond what a rule-based scorer can deliver.
* **Integration with classic factors.** Combine the Resonance gate with momentum,
  quality, and value to test whether sentiment is an *orthogonal* alpha or a
  re-statement of known risk premia.
* **Transaction-cost realism.** All Sharpes here are pre-cost. Adding a 5–10 bp
  per side cost model would let us see which versions survive net of execution.

---

## 📁 Project Structure

```
sentiment-factor-research/
├── README.md                                  # this file
├── requirements.txt                           # pip-style dependencies
├── pyproject.toml                             # PEP 621 package metadata
├── LICENSE                                    # MIT
├── .gitignore
├── src/
│   ├── __init__.py
│   ├── data_loader.py                         # S&P 500 universe + yfinance + cache
│   ├── factor_builder.py                      # 3 sub-factors + composite (winsor + z)
│   ├── backtester.py                          # quintile + long-short + perf stats
│   ├── analyzer.py                            # Spearman IC + Fama-MacBeth
│   ├── robustness.py                          # IS/OOS + regime + window sweep
│   ├── visualizer.py                          # dark-theme matplotlib (16 plot fns)
│   ├── optimization.py                        # V2 — window/freq + VIX switch
│   ├── ml_factor.py                           # V3 — LightGBM walk-forward + Resonance
│   └── news_sentiment.py                      # V4 — Finviz + VADER (+ FinBERT path)
├── notebooks/
│   ├── sentiment_factor_research.ipynb        # full §1–§13 analysis
│   └── research_summary.ipynb                 # condensed highlights
├── reports/
│   └── research_report.md                     # academic-style write-up
├── output/
│   └── figures/
│       ├── baseline_v1/                       # 10 V1 figures
│       ├── optimization_v2/                   # 9 V2 figures
│       ├── optimization_v3_ml/                # 9 V3 figures
│       └── optimization_v4_nlp/               # 6 V4 figures
└── data/                                      # parquet cache (gitignored)
```

---

## 🛠️ Tech Stack

| Layer | Tools |
|---|---|
| Scientific stack       | pandas 2.x, numpy 2.x, scipy, statsmodels |
| Plotting               | matplotlib (dark-theme), seaborn |
| Market data            | yfinance, pyarrow (parquet caching) |
| ML                     | LightGBM, scikit-learn, SHAP |
| NLP                    | finvizfinance (scraping), VADER (scoring), optional FinBERT (`pip install -e .[finbert]`) |
| Notebook               | Jupyter Lab |

---

## ⚡ Quick Start

```bash
git clone <repo-url> sentiment-factor-research
cd sentiment-factor-research
pip install -r requirements.txt

# Open the full notebook (will trigger first-time downloads if cache is empty;
# ~5 min for 500 S&P tickers, then everything is instant on re-run)
jupyter lab notebooks/sentiment_factor_research.ipynb
```

The first cell exposes a `USE_SMALL_SAMPLE` flag — set it to `True` to debug on
the first 50 tickers (downloads in ~10 s).

To regenerate every figure from scratch without the notebook:

```bash
python -c "from src.data_loader import DataLoader; DataLoader().load_prices(DataLoader().get_sp500_tickers())"
```

---

## 📝 Notes & Caveats

* **Survivorship bias.** The universe is the *current* S&P 500, so delisted names
  are missing. The long-short hedge mitigates the bias somewhat but does not
  eliminate it.
* **Transaction costs.** Not modelled. Every Sharpe in this study is pre-cost.
* **News history depth.** Finviz only retains the most recent ~100 headlines per
  ticker, so the v4 analysis runs on just 10 monthly cross-sections — directional
  evidence at best.
* **Macro context.** The study window (2015-2026) spans the COVID crash, the
  2022 inflation regime, and the 2025-26 AI-led rally. Read the regime-split
  results as a pointer to *which* macro environment the signal does and doesn't
  work in, not as a universal truth.

---

*Built and documented end-to-end as part of a personal research project; all
data, code, and figures are reproducible from this repository.*
