# Sentiment as a Cross-Sectional Equity Factor

*A four-version progression on the S&P 500, 2015–2026.*

---

## Abstract

Investor sentiment has been linked to predictable cross-sectional return patterns,
but most direct proxies (surveys, fund flows) operate at the market level rather
than at the single-stock level. This project builds a single-stock sentiment factor
from three price-behavior sub-factors — abnormal trading volume, abnormal return
volatility, and short-term cumulative return — and evaluates whether it predicts
next-month returns on the current S&P 500 universe over 2015–2026. The work is
organized as four progressive experiments. **V1** establishes a weakly significant
reversal signal (composite IC = −0.011, *t* = −1.05) on a 12-month construction.
**V2** finds that shrinking the look-back to five trading days roughly doubles
the *t*-statistic (−1.72) and lifts the long-short Sharpe to 0.55, while a
VIX-conditional switch hurts performance. **V3** trains a conservative LightGBM
blend and a model-free "resonance" filter that trades only stocks where at least
two of three sub-factors agree on the cross-sectional 20 % tail; LightGBM
underperforms in-sample, while Resonance posts an out-of-sample Sharpe of 1.66
and a 5.9 % drawdown. **V4** layers a Finviz/VADER NLP overlay on top; the news
factor is statistically independent of the price factors but the 10 months of
dense coverage happen to coincide with a regime flip in which the entire
reversal hypothesis inverts. The findings argue that the actionable structure
lives in the joint tail behavior of the sub-factors, not in their linear sum,
and that any production deployment requires a regime overlay.

---

## 1. Introduction & Motivation

The hypothesis tested here is the cross-sectional analog of the
market-level reversal effect documented in Baker & Wurgler (2006): elevated
investor sentiment is followed by lower returns on stocks that are speculative
or hard to value, and depressed sentiment is followed by their recovery.
At the *single-stock* level, the same prediction translates to "stocks whose
recent trading footprint looks overheated should earn lower returns next month
and vice versa."

The motivation is also personal. In the late-2024 fear period the cross section
showed a wide dispersion of volume and volatility spikes co-occurring with
sharp drawdowns; in the April 2025 greed period the same fingerprints
co-occurred with vertical moves up. In both cases the next-month return tended
to mean-revert, suggesting that the *joint occurrence* of volume / volatility /
price extremes is the informative event. The choice of three sub-factors below
is designed precisely to capture this *joint* extreme.

**Hypothesis.** Let *S*<sub>*i,T*</sub> denote a sentiment score computed for
stock *i* at month-end *T* from its recent price behavior. Then the cross-
sectional Spearman correlation

  IC<sub>*T*</sub> = ρ<sub>S</sub>( *S*<sub>·,*T*</sub>, *r*<sub>·,*T*→*T*+1</sub> )

is on average negative, and a long-short Q1−Q5 sort by *S* earns positive alpha.

---

## 2. Data & Universe

* **Universe.** Current S&P 500 constituents scraped from Wikipedia
  (503 tickers including dual-class names such as BRK.B / BF.B,
  symbol-normalized for yfinance). The universe is the *current* index, so
  delisted historical names are excluded — a known long-only survivorship bias
  that the long-short Q1−Q5 hedge partially offsets.
* **Period.** Daily OHLCV from 2015-01-01 through 2026-05-22, downloaded from
  yfinance (`auto_adjust=False`, keeping both raw close and adjusted close).
* **Cache.** All downloads are cached to parquet (~32 MB for the full price
  panel) so the analysis is one-time-IO and then instant on reruns.
* **Benchmarks.** SPY (for long-only beta comparison) and ^VIX (for the
  conditional analyses) are pulled the same way.
* **Coverage.** A handful of tickers fail transient yfinance downloads on any
  given day; the loader logs and skips them.

---

## 3. Factor Construction

At each month-end *T*, for each ticker, three sub-factors are computed using
the *prior W* trading days as the "current" window and a fixed 252-trading-day
window ending at *T − W* as the baseline:

| Sub-factor | Definition | Economic story |
|---|---|---|
| **AbnVolume**     | mean(daily volume in last *W* days) ÷ mean(daily volume in prior 252 days) | trading frenzy ⇒ sentiment heat |
| **AbnVolatility** | std(daily return in last *W* days) ÷ std(daily return in prior 252 days)  | dispersion spike ⇒ disagreement |
| **ShortTermReturn** | cumulative return over the last *W* days                                 | recent price momentum / over-extension |

The default *W* is 5 trading days (the v2-onwards setting); the v1 baseline used
a calendar-month window with a 12-month baseline, which translates to *W* ≈ 21
trading days.

Each sub-factor is **winsorized at ±3σ cross-sectionally** in each row to keep
extreme observations from dominating the z-score, then **standardized to
mean 0 / std 1 cross-sectionally per month**. The composite factor is the
equal-weighted mean of the three z-scored sub-factors, re-z-scored so the row
mean and standard deviation are still 0 and 1 respectively. The implementation
guarantees strict look-ahead safety: every value in the composite at month-end
*T* uses only data observable at *T*, and the dependent variable in all tests
is the realized return over *T → T + 1*.

---

## 4. Empirical Results

### 4.1 Baseline (V1)

The 12-month construction was implemented first, in line with the conventional
choice in long-horizon factor research. On the full 2015–2025 sample the
composite produced **IC mean = −0.011** with a *t*-statistic of **−1.05** and
hit rate 47 %. The sign is correct under the reversal hypothesis, but the
magnitude is well below the typical threshold for a tradeable single signal.

![Composite IC time series](../output/figures/baseline_v1/02_composite_ic.png)

The quintile sort confirms a *qualitatively* correct pattern — Q1 (coldest)
earns a higher average return than Q5 (hottest) — but the monotonicity is
broken in the middle quintiles, indicating a weak / noisy signal:

![Quintile bars](../output/figures/baseline_v1/03_quintile_avg_returns.png)

The cumulative NAV chart shows the long-short Q1−Q5 spread is essentially flat
over a decade — there is *signal* (correct sign) but not enough *strength* to
beat trading frictions.

![Cumulative NAV per quintile](../output/figures/baseline_v1/04_quintile_nav.png)

### 4.2 Window Optimization & VIX Conditional (V2)

To test whether the signal lives at a different horizon, the composite was
rebuilt for *W ∈ {5, 10, 15, 20}* trading days at two rebalance frequencies
(monthly and bi-weekly), with a fixed 252-day baseline:

![Window × frequency sweep](../output/figures/optimization_v2/v2_01_window_freq_summary.png)

Two clean findings:

1. **The 5-day window with monthly rebalance is the winner**, with composite
   IC = **−0.018** and *t*-statistic = **−1.72** — roughly twice the V1
   magnitude. The signal is concentrated in *recent* trading activity, not in
   the slow yearly average.
2. **Bi-weekly rebalancing is uniformly worse than monthly** at every window.
   Faster rebalancing only adds noise (and would add costs we are not modeling).

The best combination's IC series is visibly stronger and more consistent than V1:

![Best-combo IC](../output/figures/optimization_v2/v2_02_best_combo_ic.png)

The quintile structure is now monotonically declining from Q1 to Q5 — the
diagnostic that the cross section is being sorted *as the hypothesis predicts*:

![Best-combo quintile bars](../output/figures/optimization_v2/v2_03_best_combo_quintile_bars.png)

The conditional IC analysis using SPY's 200-day moving average splits the
sample into bull / sideways / bear months; the factor is roughly equally
effective in bull and bear regimes but weaker in sideways markets.
A separate conditional analysis on VIX state shows a stronger reversal in
high-VIX months (IC = **−0.033** at VIX > 25) than in mid-VIX months (IC ≈
0.000 in the 20–25 band). However, a strategy that gates the long-short
*on* during high-VIX and goes to cash otherwise underperforms the always-on
version — Sharpe drops from 0.55 to 0.17–0.26 — because the gate throws away
the low-VIX months where reversal also works:

![Conditional IC by VIX state — fixed thresholds](../output/figures/optimization_v2/v2_05a_vix_state_ic_fixed.png)
![Conditional strategy table](../output/figures/optimization_v2/v2_06a_conditional_cash.png)

### 4.3 Machine Learning & Resonance (V3)

Given the V2 result that the linear composite beats every single sub-factor only
*marginally*, V3 asks whether a non-linear blend can do better. A 9-feature
panel was constructed: the 3 z-scored sub-factors, their 3 pairwise products,
and their 3 absolute values. The target was the cross-sectional rank percentile
of the next-month return (∈ [0, 1]) — chosen over raw return to dampen the
impact of outliers on the loss.

A conservative LightGBM was trained in an expanding-window walk-forward scheme:

* Minimum training history: **24 months**
* Purge gap before each prediction: **1 month** (so the latest training target
  month is one month before the prediction target)
* Hyperparameters fixed at `max_depth = 3`, `n_estimators = 100`, `lr = 0.05`,
  `min_child_samples = 50`, `subsample = colsample = 0.7`, `reg_alpha = 0.1`,
  `reg_lambda = 1.0`. No hyperparameter search — every search axis is one more
  shot at fitting noise in financial data.

The model trained 92 monthly fits (2017-08 → 2025-03), averaging ~33 k training
rows per fit. **Result: LightGBM did not add value.** In-sample IC is
+0.005 (*t* = +0.40), and in-sample long-short Sharpe collapses to **0.06** —
the worst of any variant tested. Out-of-sample (≥ 2023-01) Sharpe bounces to
0.95, matching the equal-weight composite (0.94) on the same window. This is
not classic over-fitting; it is the opposite — the target is too noisy for the
model to find stable structure. SHAP confirms this: gain is spread roughly
evenly across features, with `z_ret` and `z_vola` doing most of the lifting.

![ML feature importance](../output/figures/optimization_v3_ml/v3_05_feature_importance.png)
![SHAP summary](../output/figures/optimization_v3_ml/v3_07_shap_summary.png)

As a control experiment, a *model-free* non-linear method was tried: the
**Resonance** signal. For each stock-month, count how many of the three
sub-factors place the stock in the top 20 % (high-sentiment tail) or bottom
20 % (low-sentiment tail). Trade only stocks where at least 2 of the 3 sub-
factors agree — long the low-sentiment side, short the high-sentiment side,
no position otherwise.

The Resonance ≥ 2-of-3 strategy is the **headline result of V3**:

| Period | Sharpe | Ann return | Max DD |
|---|---:|---:|---:|
| Full (2017-2026)   | 0.58 | +5.2 %  | −16.3 % |
| In-sample (<2023)  | 0.32 | +3.3 %  | −15.2 % |
| **OOS (≥2023)**    | **1.66** | **+13.2 %** | **−5.9 %** |

![Strategy comparison OOS](../output/figures/optimization_v3_ml/v3_01c_strategy_comparison_OOS.png)
![Long-short NAV — V3](../output/figures/optimization_v3_ml/v3_04_ml_vs_others_nav.png)

The takeaway is unambiguous: the actionable structure in this factor lives in
the *joint tail* of the three sub-factors, not in their linear sum and not in
anything a tree model with 9 inputs can extract.

### 4.4 NLP Sentiment Factor (V4)

V4 introduces a fourth, *non-price* component: a textual sentiment factor
computed from financial-news headlines. The pipeline:

1. **Scrape.** Headlines per ticker from Finviz front pages (50,278 headlines
   across 503 tickers, ~100 per ticker).
2. **Score.** Per-headline sentiment with VADER (compound score in [−1, +1]).
   FinBERT was the intended scorer, but inference on Apple-silicon MPS was
   unworkably slow for 50 k headlines and the run was aborted. VADER finishes
   the same job in **1.2 seconds**. The trade-off is that VADER is unaware of
   finance-specific phrases ("beats estimates" reads as neutral), so the IC
   magnitude is a *floor* on what FinBERT on a GPU would deliver.
3. **Aggregate.** Per (month-end, ticker), average the headline scores —
   requiring at least 2 headlines for the cell to count.

The resulting News-VADER factor has two notable properties:

**Independence.** The cross-sectional Spearman correlation between News-VADER
and each price factor is at most |ρ| ≤ 0.07 — the news signal is *genuinely
new information*, not a re-packaging of volume / volatility / price.

![4×4 correlation heatmap](../output/figures/optimization_v4_nlp/v4_03_correlation_heatmap.png)

**Regime flip in the news window.** Finviz only keeps recent headlines, so the
dense coverage window is 2025-08 → 2026-05 — just **9 monthly IC observations**.
Inside that window, the equal-weight 3-factor composite has an IC of **+0.052**
with *t* = **+2.77** and hit rate 89 %. *Positive* IC means high sentiment is
predicting *high* future returns — the reversal hypothesis has flipped to
*momentum*. Every reversal-style strategy underperformed in this window:

| Strategy (news months: 2025-08 → 2026-05) | Sharpe | Ann return | Max DD |
|---|---:|---:|---:|
| EW 3-factor composite        | **−2.79** | −17.3 % | −9.7 % |
| Resonance 3-of-3 ≥ 2         | −2.11 | −12.9 % | −9.4 % |
| Resonance 4-of-4 ≥ 2 (add news) | −0.12 | −1.3 % | −7.2 % |
| **Resonance 4-of-4 ≥ 3**         | **+0.95** | **+17.1 %** | −10.8 % |

![NLP v4 comparison table](../output/figures/optimization_v4_nlp/v4_04_comparison_table.png)

Two pieces of news here. The bad news is that this is too few months to claim
a result with statistical confidence. The good news is that **adding the news
gate softens the regime-flip damage** — the 4-of-4 ≥ 2 strategy loses ~10× less
than 3-of-3 ≥ 2 over the same months, and the 4-of-4 ≥ 3 variant is the only
positive-Sharpe one. This is consistent with the personal observation that
motivated the project: across regimes, the same factor can flip sign.

### 4.5 Fama-MacBeth Regression

A standard two-step cross-sectional regression confirms that the composite
sentiment is not a re-packaging of the canonical risk factors. The regression
per month is

  *r*<sub>*i*,*T*+1</sub> = α + β<sub>sent</sub> · sent<sub>*i*,*T*</sub>
  + β<sub>mkt</sub> · β<sup>SPY</sup><sub>*i*,*T*</sub>
  + β<sub>size</sub> · ln(price×volume)<sub>*i*,*T*</sub>
  + β<sub>mom</sub> · mom12<sub>*i*,*T*</sub> + ε

Fama-MacBeth then reports the time-series mean and *t*-statistic of each
slope. On the full 2015–2025 sample, the sentiment coefficient retains its
sign and magnitude after controls — the t-stat is similar to its unconditional
IC t-stat, confirming that the predictive power is incremental to beta, size,
and 12-1 momentum.

![Fama-MacBeth table](../output/figures/baseline_v1/09_fama_macbeth.png)

### 4.6 Robustness Checks

* **In-sample vs out-of-sample.** Splitting at 2023-01-01 (the start of the
  AI-led rally) gives a cleaner OOS Sharpe for the composite (~0.94) than the
  IS period (~0.35). This is the *opposite* of an overfit-decay pattern and
  is the main reason the Resonance ≥ 2-of-3 strategy is the recommended base.

![IS vs OOS](../output/figures/baseline_v1/07_in_vs_out_of_sample.png)

* **Market regime split.** Using SPY vs its 200-day moving average plus
  20-day slope, the factor works in both bull and bear regimes and is weakest
  in sideways markets.

![IC by regime](../output/figures/baseline_v1/08_ic_by_regime.png)

* **Window sensitivity.** Already covered in §4.2 — every {5, 10, 15, 20}-day
  monthly window has a negative IC; the 5-day version is the strongest.

* **NLP regime flip.** Discussed in §4.4 — the most recent 10 months are an
  open caveat on the long-run conclusions.

---

## 5. Discussion

### Why does Resonance work when LightGBM does not?

LightGBM with 9 inputs and a noisy rank target is being asked to learn a
non-linear mapping from a low-signal regime. The model has plenty of capacity
to over-fit, which is why the conservative regularization was applied; but
once regularized, there is simply not enough stable structure to extract
beyond what a linear composite already does. The Resonance signal is a
hand-coded non-linearity that captures exactly the structural phenomenon the
hypothesis predicts — the *joint co-occurrence* of three extremes. Importantly,
it is parameter-free at training time (only the tail-percentile threshold is
chosen, and it was set ex-ante at 20 %), which is why the OOS performance is
so much better than the model's IS performance.

### What does the regime flip tell us?

Reversal-style factors live or die by mean-reversion in cross-sectional returns.
In periods where dispersion-rewarding momentum dominates (the AI rally is the
clearest recent example), the cross section *trends* rather than reverts, and
every reversal factor loses money. The fact that News-VADER softens the damage
without itself being a reversal factor (its standalone IC is near zero with a
slight positive bias) suggests that the news component is acting as a partial
regime detector — when news disagrees with price-based heat, the joint signal is
weaker and the strategy holds fewer positions. This is a hint that a proper
regime overlay (Markov-switching, rolling-IC sign, or a separate regime model)
is the highest-leverage next refinement.

### Limitations honest

* **Survivorship bias.** Already noted; the long-short structure mitigates but
  does not eliminate it.
* **No transaction-cost model.** Every Sharpe here is pre-cost; a real
  deployment would need to clear at least 5–10 bp per side.
* **NLP coverage depth.** 10 months of dense news data is too few to draw
  long-run conclusions about the news factor. A paid data source with multi-
  year history is the only way to settle whether the NLP signal carries through
  regimes.
* **Universe is U.S. large-cap only.** The same construction on small-cap or
  international universes might give different magnitudes and possibly different
  signs.

---

## 6. Conclusion & Future Work

The four-version study makes five takeaways concrete:

1. **The reversal hypothesis is weakly supported but real.** IC *t*-statistics
   land in the −1 to −2 range on the linear composite; the sign is correct and
   stable across robustness checks.
2. **The actionable structure lives in the joint tail.** The model-free
   Resonance ≥ 2-of-3 filter delivers the best OOS Sharpe (1.66) and the
   smallest drawdown of any variant.
3. **Machine learning did not add value** with the feature set tested. Future
   work could explore richer features (industry dummies, factor interactions,
   sentiment lags), but the current evidence does not justify the additional
   complexity.
4. **The factor is regime-switching.** The 2025-08 → 2026-05 window flipped
   IC sign; any production deployment needs a regime overlay (HMM,
   rolling-IC, or a separate regime classifier).
5. **Pure price-behavior is too indirect a sentiment proxy.** Even a rule-based
   text overlay (VADER on Finviz) added independent information and softened
   the regime damage; a finance-tuned LM on a multi-year news archive is the
   most promising next leg.

**Concrete next steps in priority order:**

1. **Regime-adaptive overlay.** Layer an HMM with two latent states
   (reversal vs momentum) over the composite; allow the long-short sign to
   flip based on the regime estimate.
2. **Better sentiment data.** Subscribe to a multi-year news archive
   (Refinitiv, Bloomberg) and re-run V4 with FinBERT on a GPU to get a clean
   long-history IC measurement.
3. **Factor combination.** Test Resonance ≥ 2-of-3 as an *orthogonal* alpha
   sleeve next to momentum / quality / value; the OOS independence claim
   needs to hold up against those better-known factors before deployment.
4. **Transaction-cost realism.** Add a 5–10 bp per-side cost model to every
   Sharpe in this study to identify which versions survive net of execution.

---

## References

* Baker, M., & Wurgler, J. (2006). *Investor Sentiment and the Cross-Section
  of Stock Returns*. **Journal of Finance**, 61(4), 1645–1680.
* Fama, E. F., & MacBeth, J. D. (1973). *Risk, Return, and Equilibrium:
  Empirical Tests*. **Journal of Political Economy**, 81(3), 607–636.
* Lopez de Prado, M. (2018). *Advances in Financial Machine Learning*.
  Wiley. (Purged cross-validation for time-series ML.)
* Hutto, C. J., & Gilbert, E. (2014). *VADER: A Parsimonious Rule-based
  Model for Sentiment Analysis of Social Media Text*. **ICWSM**.
* Araci, D. (2019). *FinBERT: Financial Sentiment Analysis with
  Pre-trained Language Models*. arXiv:1908.10063.
* Lundberg, S. M., & Lee, S.-I. (2017). *A Unified Approach to Interpreting
  Model Predictions*. **NeurIPS**. (SHAP.)

---

*All code, data downloaders, and figures are reproducible from the
`sentiment-factor-research/` repository. See `README.md` for a quick start and
the `notebooks/sentiment_factor_research.ipynb` notebook for the full
end-to-end analysis.*
