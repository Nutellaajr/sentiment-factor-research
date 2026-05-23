"""
sentiment-factor-research
=========================

Cross-sectional sentiment factor research on the S&P 500.

Modules
-------
data_loader      : S&P 500 universe + OHLCV download / caching
factor_builder   : 3 sentiment sub-factors + composite (z-score blend)
backtester       : quintile sort + long-short + performance stats
analyzer         : Spearman IC + Fama-MacBeth cross-sectional regression
robustness       : windows / IS-OOS / market-regime / FM-with-controls
visualizer       : dark-theme, publication-style figures
optimization     : v2 — window/freq sweep + VIX-conditional strategy
ml_factor        : v3 — LightGBM walk-forward + model-free resonance signal
news_sentiment   : v4 — Finviz scraping + VADER/FinBERT sentiment factor
"""

__version__ = "0.1.0"
