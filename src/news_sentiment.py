"""
Optimization v4 — NLP news sentiment factor
-------------------------------------------
End-to-end NLP pipeline:

  1. Fetch recent news headlines per ticker (finvizfinance primary,
     yfinance fallback). Cache to parquet because crawling 500
     tickers is rate-limited.
  2. Score each headline with FinBERT (ProsusAI/finbert). The
     sentiment score is P(positive) - P(negative) ∈ [-1, +1].
  3. Aggregate to a (date, ticker) monthly panel: month_score =
     mean(headline scores).
  4. Build a wide month-end DataFrame compatible with the existing
     FactorPanel.

Realistic caveat
----------------
Free APIs typically return only the *most recent* 1-4 weeks of news,
so the resulting factor lives almost entirely in the present month.
The downstream evaluation should make this limitation explicit.
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from tqdm import tqdm

warnings.filterwarnings("ignore")


# ----------------------------------------------------------------------
# 1. News fetching
# ----------------------------------------------------------------------
def fetch_news_finviz(
    tickers: Iterable[str],
    cache_path: str | Path = "data/news_finviz.parquet",
    sleep_sec: float = 0.4,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """
    Scrape recent headlines per ticker from Finviz.

    Returns a long DataFrame:
        columns = [date, Ticker, title, source]
    `date` is a tz-naive pandas Timestamp (UTC offset stripped).
    Cached to parquet on first run.
    """
    cache_path = Path(cache_path)
    if cache_path.exists() and not force_refresh:
        print(f"[news] loading cached headlines from {cache_path}")
        return pd.read_parquet(cache_path)

    from finvizfinance.quote import finvizfinance as Q

    rows = []
    failed = []
    for t in tqdm(list(tickers), desc="finviz news"):
        try:
            df = Q(t).ticker_news()
            if df is None or len(df) == 0:
                continue
            sub = df.copy()
            sub["Ticker"] = t
            sub["title"]  = sub["Title"].astype(str).str.strip()
            sub["source"] = sub["Source"].astype(str) if "Source" in sub.columns else ""
            sub["date"]   = pd.to_datetime(sub["Date"], errors="coerce")
            rows.append(sub[["date", "Ticker", "title", "source"]])
        except Exception as e:
            failed.append((t, str(e)[:80]))
        finally:
            time.sleep(sleep_sec)

    if not rows:
        raise RuntimeError("Finviz scraping returned 0 rows for every ticker")

    df = pd.concat(rows, ignore_index=True)
    df = df.dropna(subset=["date", "title"])
    df = df[df["title"].str.len() > 5]
    df = df.sort_values(["Ticker", "date"]).reset_index(drop=True)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache_path, index=False)
    print(f"[news] cached {len(df):,} headlines from "
          f"{df.Ticker.nunique()} tickers → {cache_path}")
    if failed:
        print(f"[news] {len(failed)} tickers failed (first 5):")
        for t, msg in failed[:5]:
            print(f"      {t}: {msg}")
    return df


def fetch_news_yfinance(
    tickers: Iterable[str],
    cache_path: str | Path = "data/news_yfinance.parquet",
    sleep_sec: float = 0.3,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Fallback news source — yfinance's Ticker.news (shallower than finviz)."""
    cache_path = Path(cache_path)
    if cache_path.exists() and not force_refresh:
        return pd.read_parquet(cache_path)

    import yfinance as yf

    rows = []
    for t in tqdm(list(tickers), desc="yfinance news"):
        try:
            news = yf.Ticker(t).news or []
            for item in news:
                # Newer schema: {'id': ..., 'content': {...}}
                if "content" in item and isinstance(item["content"], dict):
                    c = item["content"]
                    title = (c.get("title") or "").strip()
                    pub = c.get("pubDate")
                    try:
                        dt = pd.to_datetime(pub, utc=True).tz_convert(None)
                    except Exception:
                        dt = pd.NaT
                    publisher = (c.get("provider") or {}).get("displayName", "")
                # Older schema
                else:
                    title = (item.get("title") or "").strip()
                    ts = item.get("providerPublishTime")
                    dt = pd.to_datetime(ts, unit="s") if ts else pd.NaT
                    publisher = item.get("publisher", "")
                if title:
                    rows.append({"date": dt, "Ticker": t,
                                 "title": title, "source": publisher})
        except Exception:
            pass
        finally:
            time.sleep(sleep_sec)

    df = pd.DataFrame(rows).dropna(subset=["date", "title"])
    df = df.sort_values(["Ticker", "date"]).reset_index(drop=True)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache_path, index=False)
    print(f"[news] cached {len(df):,} headlines → {cache_path}")
    return df


# ----------------------------------------------------------------------
# 2. FinBERT scoring
# ----------------------------------------------------------------------
@dataclass
class FinBERTScorer:
    model_name: str = "ProsusAI/finbert"
    batch_size: int = 64
    device: str | None = None     # "cuda" / "mps" / "cpu" / None=auto
    max_length: int = 128

    def __post_init__(self):
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification

        if self.device is None:
            if torch.cuda.is_available():
                self.device = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                self.device = "mps"
            else:
                self.device = "cpu"

        print(f"[FinBERT] loading {self.model_name} on {self.device} …")
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
        self._model.to(self.device)
        self._model.eval()
        # FinBERT label order: id2label = {0:'positive', 1:'negative', 2:'neutral'}
        self._id2label = self._model.config.id2label

    def score(self, texts: list[str]) -> np.ndarray:
        """
        Score a list of headlines. Returns an (n, 3) array of softmax
        probabilities in the same order as `self._id2label`.
        """
        import torch
        if len(texts) == 0:
            return np.empty((0, 3))
        outs = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            enc = self._tokenizer(
                batch,
                padding=True, truncation=True, max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)
            with torch.no_grad():
                logits = self._model(**enc).logits
                probs = torch.softmax(logits, dim=-1).cpu().numpy()
            outs.append(probs)
        return np.concatenate(outs, axis=0)

    def score_to_signed(self, texts: list[str]) -> np.ndarray:
        """Convenience wrapper: signed sentiment = P(pos) - P(neg) in [-1, +1]."""
        probs = self.score(texts)
        pos_idx = [k for k, v in self._id2label.items() if v == "positive"][0]
        neg_idx = [k for k, v in self._id2label.items() if v == "negative"][0]
        return probs[:, pos_idx] - probs[:, neg_idx]


def score_headlines(
    news_df: pd.DataFrame,
    cache_path: str | Path = "data/news_scored.parquet",
    batch_size: int = 64,
    device: str | None = None,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """
    Run FinBERT over `news_df['title']` and attach a `sentiment` column.
    Cached to parquet to avoid re-running inference.
    """
    cache_path = Path(cache_path)
    if cache_path.exists() and not force_refresh:
        print(f"[FinBERT] loading cached scored headlines from {cache_path}")
        return pd.read_parquet(cache_path)

    scorer = FinBERTScorer(batch_size=batch_size, device=device)
    titles = news_df["title"].astype(str).tolist()

    sentiment = np.empty(len(titles), dtype=float)
    # progress in chunks so users see something happen
    chunk = max(batch_size * 8, 256)
    for start in tqdm(range(0, len(titles), chunk), desc="finbert"):
        end = min(start + chunk, len(titles))
        sentiment[start:end] = scorer.score_to_signed(titles[start:end])

    out = news_df.copy()
    out["sentiment"] = sentiment
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(cache_path, index=False)
    print(f"[FinBERT] scored {len(out):,} headlines → {cache_path}")
    return out


# ----------------------------------------------------------------------
# 2b. VADER scoring (fast fallback)
# ----------------------------------------------------------------------
def score_headlines_vader(
    news_df: pd.DataFrame,
    cache_path: str | Path = "data/news_scored_vader.parquet",
    force_refresh: bool = False,
) -> pd.DataFrame:
    """
    Score every headline with VADER's compound sentiment in [-1, +1].

    Why VADER instead of FinBERT?
    -----------------------------
    FinBERT on Apple-silicon MPS is unworkably slow for ~50k headlines.
    VADER is rule-based, scores ~10k headlines/second on a single core,
    and is well-validated for news-headline-style text. The trade-off is
    that VADER doesn't know finance-specific phrases ("beats estimates"
    reads as neutral), so the magnitude of the factor's IC may be lower
    than what FinBERT could deliver — but it lets us validate the
    *pipeline* and the *factor structure* on this data without waiting
    hours for inference.
    """
    cache_path = Path(cache_path)
    if cache_path.exists() and not force_refresh:
        print(f"[VADER] loading cached scored headlines from {cache_path}")
        return pd.read_parquet(cache_path)

    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    sia = SentimentIntensityAnalyzer()

    titles = news_df["title"].astype(str).tolist()
    n = len(titles)
    sentiment = np.empty(n, dtype=float)
    for i, t in enumerate(tqdm(titles, desc="vader")):
        sentiment[i] = sia.polarity_scores(t)["compound"]

    out = news_df.copy()
    out["sentiment"] = sentiment
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(cache_path, index=False)
    print(f"[VADER] scored {len(out):,} headlines → {cache_path}")
    return out


# ----------------------------------------------------------------------
# 3. Aggregation to a monthly factor panel
# ----------------------------------------------------------------------
def build_monthly_sentiment_panel(
    scored_news: pd.DataFrame,
    month_index: pd.DatetimeIndex,
    ticker_universe: list[str] | None = None,
    min_titles_per_month: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Aggregate headline-level scores to a (month_end × ticker) wide panel.

    Returns
    -------
    sentiment_wide : DataFrame indexed by month-end (matching `month_index`)
                     with the average headline sentiment per ticker.
    coverage_wide  : same shape, but contains the count of headlines used.
    """
    df = scored_news.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date", "sentiment", "Ticker"])
    # Map each headline to its month-end
    df["month_end"] = df["date"].dt.to_period("M").dt.to_timestamp("M").dt.normalize()

    agg = df.groupby(["month_end", "Ticker"]).agg(
        sentiment=("sentiment", "mean"),
        n=("sentiment", "count"),
    ).reset_index()

    # filter sparse cells
    agg.loc[agg["n"] < min_titles_per_month, "sentiment"] = np.nan

    sentiment_wide = agg.pivot(index="month_end", columns="Ticker", values="sentiment")
    coverage_wide  = agg.pivot(index="month_end", columns="Ticker", values="n").fillna(0)

    # Reindex onto the *trading-day* month-end index used by the FactorPanel:
    # map each calendar month to the nearest existing trading-day month-end.
    cal_to_trade = {}
    for d in month_index:
        cal = pd.Timestamp(d).to_period("M").to_timestamp("M").normalize()
        cal_to_trade[cal] = d

    sentiment_wide = sentiment_wide.rename(index=cal_to_trade)
    coverage_wide  = coverage_wide.rename(index=cal_to_trade)
    sentiment_wide = sentiment_wide.reindex(index=month_index)
    coverage_wide  = coverage_wide.reindex(index=month_index).fillna(0)

    if ticker_universe is not None:
        sentiment_wide = sentiment_wide.reindex(columns=ticker_universe)
        coverage_wide  = coverage_wide.reindex(columns=ticker_universe).fillna(0)

    return sentiment_wide, coverage_wide


# ----------------------------------------------------------------------
# 4. Headline coverage summary
# ----------------------------------------------------------------------
def coverage_summary(news_df: pd.DataFrame) -> dict:
    """High-level stats on a raw or scored news DataFrame."""
    df = news_df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])
    per_tkr = df.groupby("Ticker").size()
    date_min = df["date"].min()
    date_max = df["date"].max()
    span_days = (date_max - date_min).days
    return {
        "n_headlines": int(len(df)),
        "n_tickers":   int(df["Ticker"].nunique()),
        "date_min":    date_min,
        "date_max":    date_max,
        "span_days":   span_days,
        "headlines_per_ticker_mean":   float(per_tkr.mean()),
        "headlines_per_ticker_median": float(per_tkr.median()),
        "headlines_per_ticker_min":    int(per_tkr.min()),
        "headlines_per_ticker_max":    int(per_tkr.max()),
    }
