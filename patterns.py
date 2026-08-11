"""
Scanner predicates.

These are reimplementations of the scans PKScreener ships (breakouts,
consolidation, volume spikes, RSI bands, NR4, MA reversals, 52w highs, ...).
Reimplemented rather than imported for three reasons: PKScreener gates its CLI
behind a Telegram OTP and phones home on every run, its image is 6.5 GB, and
its own backtest measures hit rate. We want the predicates, not the package.

THE ONE RULE THAT MATTERS: a predicate evaluated on date T may only see bars
up to and including T. Every rolling window that would otherwise include the
current bar in its own reference level is shifted by one. `close > rolling max`
is trivially true if the rolling max includes today's close -- that single
missing .shift(1) is the most common way a screener backtest invents an edge.

Everything is vectorised over wide (date x symbol) frames, so a predicate
returns a boolean frame of the same shape rather than a per-stock loop.
"""

from __future__ import annotations

from typing import Callable, Dict

import numpy as np
import pandas as pd

from config import PatternParams


# --------------------------------------------------------------------------
# Indicators
# --------------------------------------------------------------------------

def sma(df: pd.DataFrame, n: int) -> pd.DataFrame:
    return df.rolling(n, min_periods=n).mean()


def ema(df: pd.DataFrame, n: int) -> pd.DataFrame:
    return df.ewm(span=n, adjust=False, min_periods=n).mean()


def rsi(close: pd.DataFrame, n: int = 14) -> pd.DataFrame:
    """Wilder's RSI. ewm(alpha=1/n) is Wilder smoothing, not a simple mean --
    matching what charting packages show, so a '30' here is the 30 you'd see."""
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    avg_gain = gain.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    avg_loss = loss.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(50.0)


def macd_hist(close: pd.DataFrame, fast: int = 12, slow: int = 26,
              signal: int = 9) -> pd.DataFrame:
    line = ema(close, fast) - ema(close, slow)
    return line - line.ewm(span=signal, adjust=False, min_periods=signal).mean()


def cci(high, low, close, n: int = 20) -> pd.DataFrame:
    tp = (high + low + close) / 3.0
    ma = tp.rolling(n, min_periods=n).mean()
    md = (tp - ma).abs().rolling(n, min_periods=n).mean()
    return (tp - ma) / (0.015 * md.replace(0, np.nan))


def atr(high, low, close, n: int = 14) -> pd.DataFrame:
    prev = close.shift(1)
    tr = pd.concat([(high - low).stack(),
                    (high - prev).abs().stack(),
                    (low - prev).abs().stack()], axis=1).max(axis=1).unstack()
    return tr.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


# --------------------------------------------------------------------------
# Panel: the price frames plus everything derived from them, computed once
# --------------------------------------------------------------------------

class Panel:
    def __init__(self, open_, high, low, close, volume, p: PatternParams):
        self.open, self.high, self.low = open_, high, low
        self.close, self.volume = close, volume
        self.p = p

        self.ret = close.pct_change()
        self.rng = high - low
        self.turnover = close * volume

        self.rsi = rsi(close, p.rsi_period)
        self.macd_h = macd_hist(close)
        self.cci = cci(high, low, close)
        self.sma_fast = sma(close, p.ma_fast)
        self.sma_slow = sma(close, p.ma_slow)
        self.sma_trend = sma(close, p.ma_trend)
        self.vol_avg = volume.rolling(p.volume_lookback, min_periods=p.volume_lookback).mean()

        # Trailing-only reference levels: shift(1) so "today" is never part of
        # the level it is being compared against.
        self.prior_high_n = high.rolling(p.breakout_lookback,
                                         min_periods=p.breakout_lookback).max().shift(1)
        self.prior_high_52w = high.rolling(252, min_periods=200).max().shift(1)
        self.prior_low_n = low.rolling(p.breakout_lookback,
                                       min_periods=p.breakout_lookback).min().shift(1)

    def liquid(self) -> pd.DataFrame:
        """Tradeable-at-signal-time mask, from trailing data only."""
        med_turnover = self.turnover.rolling(20, min_periods=20).median()
        return (self.close >= self.p.min_price) & (med_turnover >= self.p.min_turnover_inr)


# --------------------------------------------------------------------------
# Predicates -- each returns a boolean frame aligned to the panel
# --------------------------------------------------------------------------

def breakout_20d(pn: Panel) -> pd.DataFrame:
    return pn.close > pn.prior_high_n


def breakout_vol_confirmed(pn: Panel) -> pd.DataFrame:
    return breakout_20d(pn) & (pn.volume > pn.p.volume_ratio * pn.vol_avg)


def breakout_weak_vol(pn: Panel) -> pd.DataFrame:
    return breakout_20d(pn) & (pn.volume <= pn.vol_avg)


def breakdown_20d(pn: Panel) -> pd.DataFrame:
    return pn.close < pn.prior_low_n


def high_52w_breakout(pn: Panel) -> pd.DataFrame:
    return pn.close > pn.prior_high_52w


def consolidation(pn: Panel) -> pd.DataFrame:
    n = pn.p.consolidation_days
    hi = pn.high.rolling(n, min_periods=n).max()
    lo = pn.low.rolling(n, min_periods=n).min()
    return (hi - lo) / lo * 100 <= pn.p.consolidation_pct


def volume_spike(pn: Panel) -> pd.DataFrame:
    return pn.volume > pn.p.volume_ratio * pn.vol_avg


def lowest_volume_20d(pn: Panel) -> pd.DataFrame:
    """PKScreener's 'early breakout detection' -- volume dried up completely."""
    n = pn.p.low_volume_lookback
    return pn.volume <= pn.volume.rolling(n, min_periods=n).min()


def rsi_oversold(pn: Panel) -> pd.DataFrame:
    return pn.rsi < pn.p.rsi_oversold


def rsi_overbought(pn: Panel) -> pd.DataFrame:
    return pn.rsi > pn.p.rsi_overbought


def rsi_macd_bullish(pn: Panel) -> pd.DataFrame:
    return (pn.rsi > 55) & (pn.macd_h > 0) & (pn.macd_h.shift(1) <= 0)


def momentum_rsi_cci(pn: Panel) -> pd.DataFrame:
    return (pn.rsi > 60) & (pn.cci > 100)


def nr4(pn: Panel) -> pd.DataFrame:
    n = pn.p.nr_lookback
    return pn.rng <= pn.rng.rolling(n, min_periods=n).min()


def inside_bar(pn: Panel) -> pd.DataFrame:
    return (pn.high < pn.high.shift(1)) & (pn.low > pn.low.shift(1))


def ma_reversal_up(pn: Panel) -> pd.DataFrame:
    """Close crosses up through the 50-day today."""
    return (pn.close > pn.sma_slow) & (pn.close.shift(1) <= pn.sma_slow.shift(1))


def golden_stack(pn: Panel) -> pd.DataFrame:
    return (pn.close > pn.sma_fast) & (pn.sma_fast > pn.sma_slow) & (pn.sma_slow > pn.sma_trend)


def gap_up(pn: Panel) -> pd.DataFrame:
    return pn.open > pn.close.shift(1) * (1 + pn.p.gap_pct / 100)


def three_day_2pct(pn: Panel) -> pd.DataFrame:
    up = pn.ret >= 0.02
    return up & up.shift(1) & up.shift(2)


def above_200sma(pn: Panel) -> pd.DataFrame:
    """Not a setup -- a control. If a 'pattern' can't beat plain trend
    membership, it isn't adding anything."""
    return pn.close > pn.sma_trend


REGISTRY: Dict[str, Callable[[Panel], pd.DataFrame]] = {
    "breakout_20d": breakout_20d,
    "breakout_vol_confirmed": breakout_vol_confirmed,
    "breakout_weak_vol": breakout_weak_vol,
    "breakdown_20d": breakdown_20d,
    "high_52w_breakout": high_52w_breakout,
    "consolidation": consolidation,
    "volume_spike": volume_spike,
    "lowest_volume_20d": lowest_volume_20d,
    "rsi_oversold": rsi_oversold,
    "rsi_overbought": rsi_overbought,
    "rsi_macd_bullish": rsi_macd_bullish,
    "momentum_rsi_cci": momentum_rsi_cci,
    "nr4": nr4,
    "inside_bar": inside_bar,
    "ma_reversal_up": ma_reversal_up,
    "golden_stack": golden_stack,
    "gap_up": gap_up,
    "three_day_2pct": three_day_2pct,
    "above_200sma": above_200sma,
}

# Predicates that are short-side by construction. Their forward returns get
# sign-flipped before evaluation so "positive" means "the setup worked".
SHORT_SIDE = {"breakdown_20d", "rsi_overbought"}
