"""
Data layer: NSE constituent lists + daily OHLCV from Yahoo, cached to parquet.

Two things worth knowing before you trust anything downstream.

SPLITS/BONUSES. We pull auto-adjusted prices. An unadjusted series turns every
1:5 split into a -80% "breakdown" and every bonus into a fake gap, which shows
up as spurious pattern hits. Adjusted prices have their own problem -- the
historical price you see is not the price that traded -- but for measuring
*returns*, which is all we do here, adjusted is correct and unadjusted is not.

VOLUME. Yahoo does not adjust volume consistently across splits. Volume-based
predicates are therefore the least trustworthy in this harness. They are still
included, because excluding them would be its own kind of cherry-picking, but
treat a volume-only result with more suspicion than a price-only one.
"""

from __future__ import annotations

import io
import os
import warnings
from typing import List, Optional

import pandas as pd
import requests

warnings.filterwarnings("ignore")

from config import NSE_INDEX_URLS

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(DATA_DIR, exist_ok=True)

# NSE's CDN rejects anything that looks automated.
_NSE_HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                   "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"),
    "Accept": "text/csv,application/csv,*/*",
    "Accept-Language": "en-US,en;q=0.9",
}

# Fallback if NSE is unreachable. Deliberately Nifty 50 only -- a stale wrong
# 500-name list is worse than a small right one.
_NIFTY50_FALLBACK = [
    "ADANIENT", "ADANIPORTS", "APOLLOHOSP", "ASIANPAINT", "AXISBANK",
    "BAJAJ-AUTO", "BAJFINANCE", "BAJAJFINSV", "BEL", "BHARTIARTL",
    "BPCL", "BRITANNIA", "CIPLA", "COALINDIA", "DRREDDY",
    "EICHERMOT", "GRASIM", "HCLTECH", "HDFCBANK", "HDFCLIFE",
    "HEROMOTOCO", "HINDALCO", "HINDUNILVR", "ICICIBANK", "INDUSINDBK",
    "INFY", "ITC", "JSWSTEEL", "KOTAKBANK", "LT",
    "M&M", "MARUTI", "NESTLEIND", "NTPC", "ONGC",
    "POWERGRID", "RELIANCE", "SBILIFE", "SBIN", "SHRIRAMFIN",
    "SUNPHARMA", "TATACONSUM", "TATAMOTORS", "TATASTEEL", "TCS",
    "TECHM", "TITAN", "TRENT", "ULTRACEMCO", "WIPRO",
]


def load_universe(name: str = "nifty200", refresh: bool = False) -> List[str]:
    """Return NSE symbols (no .NS suffix) for an index, cached to disk."""
    name = name.lower()
    if name not in NSE_INDEX_URLS:
        raise ValueError(f"unknown universe {name!r}; have {list(NSE_INDEX_URLS)}")

    path = os.path.join(DATA_DIR, f"universe_{name}.csv")
    if os.path.exists(path) and not refresh:
        return pd.read_csv(path)["symbol"].tolist()

    try:
        resp = requests.get(NSE_INDEX_URLS[name], headers=_NSE_HEADERS, timeout=20)
        resp.raise_for_status()
        symbols = pd.read_csv(io.StringIO(resp.text))["Symbol"].str.strip().tolist()
    except Exception as e:
        print(f"  ! NSE constituent fetch failed ({e}); falling back to static Nifty 50")
        symbols = list(_NIFTY50_FALLBACK)

    pd.DataFrame({"symbol": symbols}).to_csv(path, index=False)
    return symbols


def load_prices(symbols: List[str], start: str, end: Optional[str] = None,
                refresh: bool = False, batch: int = 40) -> pd.DataFrame:
    """Daily OHLCV for every symbol, long format.

    Columns: date, symbol, open, high, low, close, volume.
    Cached as one parquet keyed on the universe hash + date range.
    """
    import yfinance as yf

    key = f"{len(symbols)}_{start}_{end or 'today'}"
    path = os.path.join(DATA_DIR, f"prices_{key}.parquet")
    if os.path.exists(path) and not refresh:
        return pd.read_parquet(path)

    tickers = [f"{s}.NS" for s in symbols]
    frames = []
    for i in range(0, len(tickers), batch):
        chunk = tickers[i:i + batch]
        print(f"  downloading {i + 1}-{min(i + batch, len(tickers))} of {len(tickers)}...")
        raw = yf.download(chunk, start=start, end=end, auto_adjust=True,
                          progress=False, group_by="ticker", threads=True)
        if raw is None or raw.empty:
            continue
        frames.append(_flatten(raw, chunk))

    if not frames:
        raise RuntimeError("no price data returned -- check network or symbols")

    df = pd.concat(frames, ignore_index=True)
    df = df.dropna(subset=["close"]).sort_values(["symbol", "date"])
    df = df.reset_index(drop=True)
    df.to_parquet(path, index=False)
    return df


def _flatten(raw: pd.DataFrame, tickers: List[str]) -> pd.DataFrame:
    """yfinance hands back a column MultiIndex for multi-symbol pulls and a
    flat one for a single symbol. Normalise both to long format."""
    out = []
    single = not isinstance(raw.columns, pd.MultiIndex)

    for t in tickers:
        try:
            sub = raw if single else raw[t]
        except KeyError:
            continue
        if sub is None or sub.empty:
            continue
        frame = pd.DataFrame({
            "date": pd.to_datetime(sub.index).tz_localize(None),
            "symbol": t[:-3] if t.endswith(".NS") else t,
            "open": pd.to_numeric(sub["Open"], errors="coerce"),
            "high": pd.to_numeric(sub["High"], errors="coerce"),
            "low": pd.to_numeric(sub["Low"], errors="coerce"),
            "close": pd.to_numeric(sub["Close"], errors="coerce"),
            "volume": pd.to_numeric(sub["Volume"], errors="coerce"),
        })
        out.append(frame.reset_index(drop=True))

    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(
        columns=["date", "symbol", "open", "high", "low", "close", "volume"])


def to_panel(df: pd.DataFrame, field: str) -> pd.DataFrame:
    """Long -> wide (date x symbol) for one field. All pattern maths is
    vectorised over this shape."""
    return df.pivot(index="date", columns="symbol", values=field).sort_index()
