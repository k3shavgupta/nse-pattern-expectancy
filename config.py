"""
Central configuration.

Same rule as the BTC harness: every tunable number lives here, in one place,
because parameters scattered through the code get tuned by accident and you
never find out how many degrees of freedom you actually spent.

The defaults here are deliberately pessimistic. Costs are real NSE delivery
costs, entry is the next open rather than the signal close, and the benchmark
is the same universe on the same days. Each of those choices removes edge that
a friendlier setup would have shown you. That is the intent.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import List, Optional


# --------------------------------------------------------------------------
# Universe / data
# --------------------------------------------------------------------------

DEFAULT_START = "2018-01-01"

# NSE publishes current index constituents here. Note the word *current* --
# see SURVIVORSHIP in README. There is no free point-in-time membership feed,
# so this is the honest limitation of the whole exercise, not a bug to fix.
NSE_INDEX_URLS = {
    "nifty50": "https://nsearchives.nseindia.com/content/indices/ind_nifty50list.csv",
    "nifty100": "https://nsearchives.nseindia.com/content/indices/ind_nifty100list.csv",
    "nifty200": "https://nsearchives.nseindia.com/content/indices/ind_nifty200list.csv",
    "nifty500": "https://nsearchives.nseindia.com/content/indices/ind_nifty500list.csv",
}

BENCHMARK_TICKER = "^NSEI"   # Nifty 50, used only for regime tagging


# --------------------------------------------------------------------------
# Costs -- real Zerodha-equivalent NSE equity *delivery* costs, round trip
# --------------------------------------------------------------------------

@dataclass
class Costs:
    """Round-trip cost in basis points of notional.

    STT dominates and is not negotiable, which is why short holding periods on
    NSE cash have to clear a bar that intraday-fee markets do not. Slippage is
    per side and assumes a marketable order in a liquid name; smallcaps are
    worse than this, not better.
    """
    stt_bps: float = 20.0          # 0.1% buy + 0.1% sell, delivery
    exchange_gst_bps: float = 3.0  # txn charges + SEBI + stamp + GST, combined
    slippage_bps: float = 10.0     # per side
    brokerage_bps: float = 0.0     # discount broker, equity delivery

    def round_trip_bps(self) -> float:
        return (self.stt_bps + self.exchange_gst_bps
                + self.brokerage_bps + 2 * self.slippage_bps)


# --------------------------------------------------------------------------
# Pattern parameters
# --------------------------------------------------------------------------

@dataclass
class PatternParams:
    """Knobs for the scanner predicates in patterns.py.

    These mirror PKScreener's defaults where it has one, so the numbers being
    tested are the numbers people actually screen with -- not values chosen
    because they happened to look good here.
    """
    breakout_lookback: int = 20        # N-day high for a breakout
    consolidation_days: int = 20
    consolidation_pct: float = 10.0    # (high-low)/low over the window
    volume_lookback: int = 20
    volume_ratio: float = 2.5          # pkscreener.ini default
    rsi_period: int = 14
    rsi_oversold: float = 30.0
    rsi_overbought: float = 70.0
    ma_fast: int = 20
    ma_slow: int = 50
    ma_trend: int = 200
    gap_pct: float = 2.0
    nr_lookback: int = 4               # NR4
    low_volume_lookback: int = 20

    # Liquidity floor. Applied at signal time from trailing data only.
    # Without this you are measuring the behaviour of stocks nobody can trade.
    min_price: float = 20.0
    min_turnover_inr: float = 1e7      # Rs 1 crore median daily turnover, 20d


# --------------------------------------------------------------------------
# Sampling / evaluation
# --------------------------------------------------------------------------

@dataclass
class EvalParams:
    """How the forward returns are measured and pooled.

    horizons
        Trading days held. Each is evaluated on its own non-overlapping date
        grid, so consecutive observations do not share bars. Overlapping
        windows are the single easiest way to make n look 10x bigger than the
        information content justifies.

    cluster_by_date
        A day where 40 stocks fire is not 40 independent observations -- it is
        mostly one observation about that day's market. With this on, each date
        collapses to one cross-sectional mean before any statistic is computed.
        Leave it on. The naive number is reported alongside so you can see the
        size of the lie.
    """
    horizons: List[int] = field(default_factory=lambda: [1, 5, 10, 22])
    cluster_by_date: bool = True
    wilson_z: float = 1.645            # 95% one-sided lower bound
    min_dates: int = 20                # below this, refuse to report a verdict
    min_signals: int = 50
    in_sample_frac: float = 0.65       # the rest is touched once, at the end


@dataclass
class Config:
    universe: str = "nifty200"
    start: str = DEFAULT_START
    end: Optional[str] = None
    costs: Costs = field(default_factory=Costs)
    patterns: PatternParams = field(default_factory=PatternParams)
    evaluation: EvalParams = field(default_factory=EvalParams)

    def to_dict(self) -> dict:
        return asdict(self)
