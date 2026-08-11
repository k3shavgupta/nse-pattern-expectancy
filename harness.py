"""
The measurement machine.

For every pattern and every holding period it produces two numbers that answer
two different questions:

  NET RETURN   -- what you'd have made, after real NSE costs, buying every
                  signal. Answers "is this a business?"
  EXCESS       -- the same thing minus what a random liquid stock in the same
                  universe did over the same days. Answers "does this pattern
                  select anything, or is it just a long position?"

Excess is the one that kills strategies. In a market that drifted up for six
years, almost any long-only screen shows a positive net return. Subtracting the
universe on the *same dates* removes the drift and the regime, and what's left
is the selection skill -- usually nothing. Note that costs cancel in the excess
(both legs pay them), so excess is a clean measure of selection while net is
the one that pays for dinner.

Three structural choices, all of which reduce the measured edge:

  ENTRY AT THE NEXT OPEN. A scan run on date T's close can only be acted on at
  T+1's open. Entering at T's close would let the harness trade on information
  it did not have, and on a breakout day that gap is most of the "edge".

  NON-OVERLAPPING WINDOWS. For a 22-day horizon we sample every 22nd trading
  day. Consecutive 22-day forward returns sampled daily share 21/22 of their
  bars; treating them as independent inflates n by ~22x and makes any t-stat
  meaningless.

  ONE OBSERVATION PER DATE. See EvalParams.cluster_by_date.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from config import Config
from patterns import REGISTRY, SHORT_SIDE, Panel


@dataclass
class Observations:
    """Everything measured for one (pattern, horizon) pair."""
    pattern: str
    horizon: int
    per_signal: pd.DataFrame   # date, symbol, ret_net, excess
    per_date: pd.DataFrame     # date, n_signals, ret_net, baseline, excess

    @property
    def n_signals(self) -> int:
        return len(self.per_signal)

    @property
    def n_dates(self) -> int:
        return len(self.per_date)


def build_panel(prices: pd.DataFrame, cfg: Config) -> Panel:
    from data import to_panel
    fields = {f: to_panel(prices, f) for f in
              ("open", "high", "low", "close", "volume")}
    return Panel(fields["open"], fields["high"], fields["low"],
                 fields["close"], fields["volume"], cfg.patterns)


def forward_returns(pn: Panel, horizon: int) -> pd.DataFrame:
    """GROSS return of entering at T+1 open and exiting at T+1+horizon open,
    indexed at T so it lines up with the signal that produced it.

    Gross, not net, on purpose. Costs are applied downstream *after* the
    long/short sign, because a short pays costs too -- subtracting them here
    and then negating the result would hand every short position a credit
    equal to twice the round trip.
    """
    entry = pn.open.shift(-1)
    exit_ = pn.open.shift(-(1 + horizon))
    return exit_ / entry - 1.0


def _date_grid(dates: pd.DatetimeIndex, horizon: int) -> pd.DatetimeIndex:
    """Every horizon-th trading day, so forward windows never overlap."""
    return dates[::max(horizon, 1)]


def collect(pn: Panel, cfg: Config, patterns: Optional[List[str]] = None
            ) -> Dict[str, Observations]:
    """Run every pattern over every horizon. Returns {f'{name}@{h}': Observations}."""
    names = patterns or list(REGISTRY)
    cost_frac = cfg.costs.round_trip_bps() / 10_000.0
    liquid = pn.liquid()
    out: Dict[str, Observations] = {}

    for h in cfg.evaluation.horizons:
        fwd = forward_returns(pn, h)
        grid = _date_grid(pn.close.index, h)

        # Benchmark: the equal-weight mean of every liquid, tradeable name on
        # the same date. This is what "no skill" looks like. Gross, like fwd --
        # the sign and the costs are applied together, per pattern, below.
        tradeable = liquid & fwd.notna()
        baseline = fwd.where(tradeable).mean(axis=1)

        for name in names:
            sig = REGISTRY[name](pn).fillna(False) & tradeable
            sign = -1.0 if name in SHORT_SIDE else 1.0

            sig_g = sig.loc[sig.index.intersection(grid)]
            fwd_g = fwd.loc[sig_g.index]
            base_g = baseline.loc[sig_g.index]

            stacked = fwd_g.where(sig_g).stack(dropna=True)
            if stacked.empty:
                out[f"{name}@{h}"] = Observations(name, h, _empty_signal(),
                                                  _empty_date())
                continue

            # Sign first, then charge the round trip. Both the signal leg and
            # the benchmark leg pay it, which is why costs cancel in the excess
            # but not in the net.
            per_signal = stacked.rename("gross").reset_index()
            per_signal.columns = ["date", "symbol", "gross"]
            per_signal["ret_net"] = sign * per_signal["gross"] - cost_frac
            per_signal["baseline"] = (sign * per_signal["date"].map(base_g)
                                      - cost_frac)
            per_signal["excess"] = per_signal["ret_net"] - per_signal["baseline"]

            g = per_signal.groupby("date")
            per_date = pd.DataFrame({
                "n_signals": g.size(),
                "ret_net": g["ret_net"].mean(),
                "baseline": g["baseline"].mean(),
                "excess": g["excess"].mean(),
            }).reset_index()

            out[f"{name}@{h}"] = Observations(name, h, per_signal, per_date)

    return out


def split_observations(obs: Observations, frac: float):
    """Chronological in-sample / out-of-sample split on the date axis."""
    if obs.n_dates == 0:
        return obs, obs
    cut_date = obs.per_date["date"].quantile(frac)
    def _slice(keep_early: bool) -> Observations:
        m_d = (obs.per_date["date"] <= cut_date) if keep_early else (obs.per_date["date"] > cut_date)
        m_s = (obs.per_signal["date"] <= cut_date) if keep_early else (obs.per_signal["date"] > cut_date)
        return Observations(obs.pattern, obs.horizon,
                            obs.per_signal[m_s].reset_index(drop=True),
                            obs.per_date[m_d].reset_index(drop=True))
    return _slice(True), _slice(False)


def _empty_signal() -> pd.DataFrame:
    return pd.DataFrame(columns=["date", "symbol", "ret_net", "baseline", "excess"])


def _empty_date() -> pd.DataFrame:
    return pd.DataFrame(columns=["date", "n_signals", "ret_net", "baseline", "excess"])
