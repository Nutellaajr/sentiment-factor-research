"""
Module 1: Data Loader
---------------------
Fetches S&P 500 constituent list from Wikipedia and downloads daily OHLCV
history from yfinance. Caches everything to local parquet files so the
download only happens once.

Usage
-----
    from src.data_loader import DataLoader

    dl = DataLoader(start="2015-01-01", end="2025-05-01")
    tickers = dl.get_sp500_tickers()
    prices  = dl.load_prices(tickers)            # MultiIndex DataFrame
    bench   = dl.load_benchmark("SPY")
"""

from __future__ import annotations

import io
import os
import time
import urllib.request
import warnings
from pathlib import Path
from typing import Iterable

import pandas as pd
import yfinance as yf
from tqdm import tqdm

warnings.filterwarnings("ignore", category=FutureWarning)


SP500_WIKI_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"


class DataLoader:
    def __init__(
        self,
        start: str = "2015-01-01",
        end: str = "2025-05-01",
        data_dir: str | Path = "data",
        batch_size: int = 50,
        max_retries: int = 3,
    ):
        self.start = start
        self.end = end
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.batch_size = batch_size
        self.max_retries = max_retries

    # ------------------------------------------------------------------
    # Universe
    # ------------------------------------------------------------------
    def get_sp500_tickers(self, force_refresh: bool = False) -> list[str]:
        """Fetch current S&P 500 tickers from Wikipedia and cache locally."""
        cache = self.data_dir / "sp500_tickers.csv"
        if cache.exists() and not force_refresh:
            return pd.read_csv(cache)["Symbol"].tolist()

        # Wikipedia blocks the default urllib UA, so fetch with a browser header.
        req = urllib.request.Request(
            SP500_WIKI_URL,
            headers={"User-Agent": "Mozilla/5.0 (compatible; sentiment-research/1.0)"},
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            html = resp.read().decode("utf-8", errors="replace")
        tables = pd.read_html(io.StringIO(html))
        df = tables[0][["Symbol", "Security", "GICS Sector"]].copy()
        # yfinance uses "-" rather than "." (e.g. BRK.B -> BRK-B)
        df["Symbol"] = df["Symbol"].str.replace(".", "-", regex=False)
        df.to_csv(cache, index=False)
        return df["Symbol"].tolist()

    # ------------------------------------------------------------------
    # Prices
    # ------------------------------------------------------------------
    def _download_batch(self, tickers: list[str]) -> pd.DataFrame:
        """Download a batch of tickers. Returns a long-format DataFrame."""
        for attempt in range(self.max_retries):
            try:
                data = yf.download(
                    tickers,
                    start=self.start,
                    end=self.end,
                    auto_adjust=False,   # keep raw OHLCV + Adj Close
                    progress=False,
                    group_by="ticker",
                    threads=True,
                    timeout=30,
                )
                if data is None or data.empty:
                    raise ValueError("yfinance returned empty frame")
                return self._reshape_to_long(data, tickers)
            except Exception as e:
                if attempt == self.max_retries - 1:
                    print(f"  ! batch failed after {self.max_retries} tries: {e}")
                    return pd.DataFrame()
                time.sleep(2 ** attempt)
        return pd.DataFrame()

    @staticmethod
    def _reshape_to_long(data: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
        """Turn the yfinance wide MultiIndex frame into long form."""
        rows = []
        if isinstance(data.columns, pd.MultiIndex):
            for t in tickers:
                if t not in data.columns.get_level_values(0):
                    continue
                df = data[t].copy()
                df["Ticker"] = t
                rows.append(df)
        else:
            # single ticker case
            df = data.copy()
            df["Ticker"] = tickers[0]
            rows.append(df)

        if not rows:
            return pd.DataFrame()

        out = pd.concat(rows)
        out = out.reset_index().rename(columns={"Date": "date"})
        out = out.dropna(subset=["Close"])
        keep = ["date", "Ticker", "Open", "High", "Low", "Close", "Adj Close", "Volume"]
        out = out[[c for c in keep if c in out.columns]]
        return out

    def load_prices(
        self,
        tickers: Iterable[str],
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        """
        Returns a long DataFrame:
            columns = [date, Ticker, Open, High, Low, Close, Adj Close, Volume]
        """
        cache = self.data_dir / "prices.parquet"
        if cache.exists() and not force_refresh:
            print(f"[data_loader] Loading cached prices from {cache}")
            return pd.read_parquet(cache)

        tickers = list(tickers)
        print(f"[data_loader] Downloading {len(tickers)} tickers from yfinance "
              f"({self.start} → {self.end})")

        all_frames = []
        batches = [
            tickers[i:i + self.batch_size]
            for i in range(0, len(tickers), self.batch_size)
        ]
        for batch in tqdm(batches, desc="downloading"):
            df = self._download_batch(batch)
            if not df.empty:
                all_frames.append(df)

        if not all_frames:
            raise RuntimeError("No data downloaded.")

        prices = pd.concat(all_frames, ignore_index=True)
        prices["date"] = pd.to_datetime(prices["date"])
        prices = prices.sort_values(["Ticker", "date"]).reset_index(drop=True)

        n_tickers = prices["Ticker"].nunique()
        print(f"[data_loader] Got {len(prices):,} rows for {n_tickers} tickers")

        prices.to_parquet(cache, index=False)
        print(f"[data_loader] Cached → {cache}")
        return prices

    # ------------------------------------------------------------------
    # Benchmark
    # ------------------------------------------------------------------
    def load_benchmark(self, symbol: str = "SPY", force_refresh: bool = False) -> pd.DataFrame:
        cache = self.data_dir / f"benchmark_{symbol}.parquet"
        if cache.exists() and not force_refresh:
            return pd.read_parquet(cache)

        df = yf.download(
            symbol, start=self.start, end=self.end,
            auto_adjust=False, progress=False,
        )
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.reset_index().rename(columns={"Date": "date"})
        df["Ticker"] = symbol
        df.to_parquet(cache, index=False)
        return df


# ----------------------------------------------------------------------
# Helpers used downstream
# ----------------------------------------------------------------------
def to_wide(prices: pd.DataFrame, field: str = "Adj Close") -> pd.DataFrame:
    """Pivot long-form prices to wide (date × ticker)."""
    return (
        prices.pivot(index="date", columns="Ticker", values=field)
              .sort_index()
    )


def compute_daily_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Daily simple returns from Adj Close. Long form input, long form output."""
    px = to_wide(prices, "Adj Close")
    ret = px.pct_change()
    long = ret.stack().reset_index()
    long.columns = ["date", "Ticker", "ret"]
    return long


if __name__ == "__main__":
    # Smoke test on a tiny universe
    dl = DataLoader(start="2023-01-01", end="2024-01-01", data_dir="data_smoke")
    sample = ["AAPL", "MSFT", "NVDA", "JPM", "XOM"]
    df = dl.load_prices(sample, force_refresh=True)
    print(df.head())
    print(df.groupby("Ticker").size())
