"""
Tests of the harness itself, not of any strategy.

A backtest that reports "no edge" is worthless if it would report "no edge" on
data with an edge planted in it, and a backtest that reports an edge is worse
than worthless if it does so on pure noise. Both directions get checked here.

  1. WILSON      -- known values, monotonicity, large-n convergence.
  2. NO-LOOKAHEAD-- on random walks, every pattern must measure ~zero excess.
                    A positive result here means information is leaking backward.
  3. PLANTED EDGE-- on data where breakouts genuinely predict, the harness must
                    find it. Catches a harness that is merely always negative.
  4. POINT-IN-TIME- the breakout reference level must exclude the current bar.

Run: python run.py selftest
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import Config
from harness import build_panel, collect
from patterns import Panel
from stats import bonferroni_threshold, evaluate_all, wilson_lower_bound

SEED = 20260802
N_SYMBOLS = 60
N_DAYS = 1400


# --------------------------------------------------------------------------

def _synthetic(planted: float = 0.0, seed: int = SEED) -> pd.DataFrame:
    """Random-walk OHLCV. With planted > 0, a stock that closes above its prior
    20-day high gets `planted` extra drift per day for the next 5 days -- a real,
    known, causal edge the harness is required to recover."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2019-01-01", periods=N_DAYS)
    rows = []

    for s in range(N_SYMBOLS):
        rets = rng.normal(0.0004, 0.018, N_DAYS)
        close = np.empty(N_DAYS)
        close[0] = 100.0 * np.exp(rng.normal(0, 0.5))
        boost = np.zeros(N_DAYS)

        for t in range(1, N_DAYS):
            close[t] = close[t - 1] * (1 + rets[t] + boost[t])
            if planted and t >= 21:
                window = close[t - 20:t]           # strictly prior bars
                if close[t] > window.max():
                    boost[t + 1:t + 6] += planted

        # Open = prior close (no overnight gap) so entry-at-next-open is exact.
        open_ = np.concatenate([[close[0]], close[:-1]])
        noise = np.abs(rng.normal(0, 0.004, N_DAYS)) * close
        rows.append(pd.DataFrame({
            "date": dates,
            "symbol": f"SYN{s:03d}",
            "open": open_,
            "high": np.maximum(open_, close) + noise,
            "low": np.minimum(open_, close) - noise,
            "close": close,
            "volume": rng.lognormal(14, 0.5, N_DAYS),
        }))

    return pd.concat(rows, ignore_index=True)


def _cfg() -> Config:
    cfg = Config(universe="nifty50")
    cfg.evaluation.horizons = [5]
    cfg.patterns.min_turnover_inr = 0.0     # synthetic prices aren't real rupees
    cfg.patterns.min_price = 0.0
    return cfg


def _run(prices: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    return evaluate_all(collect(build_panel(prices, cfg), cfg), cfg)


# --------------------------------------------------------------------------
# 1. Wilson
# --------------------------------------------------------------------------

def test_wilson():
    assert wilson_lower_bound(0, 0) == 0.0

    # Textbook Wilson score bounds, both tails. 7/10 -- the case that matters --
    # reports ~0.44 rather than 0.70: ten observations know almost nothing.
    assert abs(wilson_lower_bound(7, 10, 1.645) - 0.4417) < 0.001, "7/10 @z=1.645"
    assert abs(wilson_lower_bound(7, 10, 1.96) - 0.3968) < 0.001, "7/10 @z=1.96"
    assert abs(wilson_lower_bound(700, 1000, 1.645) - 0.6756) < 0.001, "700/1000 @z=1.645"

    # Same ratio, more data -> a tighter (higher) lower bound, always.
    bounds = [wilson_lower_bound(int(0.7 * n), n, 1.645) for n in (10, 50, 200, 1000, 10000)]
    assert all(b1 < b2 for b1, b2 in zip(bounds, bounds[1:])), "must tighten with n"
    assert bounds[-1] < 0.70, "must never exceed the point estimate"

    # A coin flip must not clear 50% however you slice it.
    assert wilson_lower_bound(50, 100, 1.645) < 0.50
    print("  [ok] wilson: known values, monotone in n, never exceeds p-hat")


# --------------------------------------------------------------------------
# 2. No lookahead
# --------------------------------------------------------------------------

def test_no_lookahead():
    cfg = _cfg()
    df = _run(_synthetic(planted=0.0), cfg).dropna(subset=["excess_mean"])
    assert not df.empty, "harness produced nothing on synthetic data"

    thr = bonferroni_threshold(len(df))
    worst = df.reindex(df["excess_t"].abs().sort_values(ascending=False).index).iloc[0]
    survivors = df[df["verdict"] == "SURVIVES"]

    assert abs(df["excess_mean"].mean()) < 0.15, (
        f"mean excess on noise = {df['excess_mean'].mean():.3f}% -- expected ~0")
    assert abs(worst["excess_t"]) < thr, (
        f"{worst['pattern']} hit t={worst['excess_t']:.2f} on pure noise "
        f"(bar {thr:.2f}) -- information is leaking backward")
    assert survivors.empty, f"{list(survivors['pattern'])} 'survived' on random walks"

    print(f"  [ok] no-lookahead: {len(df)} patterns on random walks, "
          f"mean excess {df['excess_mean'].mean():+.3f}%, "
          f"max |t| {abs(worst['excess_t']):.2f} < {thr:.2f}, 0 survivors")


# --------------------------------------------------------------------------
# 3. Planted edge
# --------------------------------------------------------------------------

def test_planted_edge():
    cfg = _cfg()
    df = _run(_synthetic(planted=0.004), cfg)
    row = df[(df["pattern"] == "breakout_20d") & (df["horizon"] == 5)].iloc[0]

    assert row["excess_mean"] > 0.5, (
        f"planted a +0.4%/day edge after breakouts and the harness measured "
        f"only {row['excess_mean']:+.2f}% excess -- it cannot detect real edges")
    assert row["excess_t"] > 2.0, f"planted edge had t={row['excess_t']:.2f}"
    assert row["verdict"] == "SURVIVES", f"planted edge got verdict {row['verdict']!r}"

    print(f"  [ok] planted-edge: breakout_20d recovered at "
          f"{row['excess_mean']:+.2f}% excess, t={row['excess_t']:.1f}, "
          f"wilson LB {row['wilson_lb']:.0f}%")


# --------------------------------------------------------------------------
# 4. Point-in-time reference levels
# --------------------------------------------------------------------------

def test_point_in_time():
    cfg = _cfg()
    prices = _synthetic(planted=0.0)
    pn = build_panel(prices, cfg)

    # The 20-day high used for comparison must be built from bars strictly
    # before today. Rebuild it the wrong way and confirm they differ.
    wrong = pn.high.rolling(cfg.patterns.breakout_lookback,
                            min_periods=cfg.patterns.breakout_lookback).max()
    right = pn.prior_high_n
    assert not right.equals(wrong), "prior_high_n is not shifted -- lookahead"
    assert right.iloc[25:].equals(wrong.shift(1).iloc[25:]), "shift is not exactly one bar"

    # And the naive version must fire far less often, because a bar can rarely
    # exceed a maximum that includes itself.
    n_right = int((pn.close > right).sum().sum())
    n_wrong = int((pn.close > wrong).sum().sum())
    assert n_right > n_wrong, "sanity: shifted level should trigger more often"

    print(f"  [ok] point-in-time: reference level excludes the current bar "
          f"({n_right:,} signals vs {n_wrong:,} if it didn't)")


# --------------------------------------------------------------------------
# 5. Costs are a drag on BOTH sides
# --------------------------------------------------------------------------

def test_short_side_costs():
    """A short pays the round trip too.

    This exists because it caught a real bug: costs were being subtracted from
    the gross return *before* the long/short sign was applied, so negating a
    short's return also negated its costs and handed it a credit of twice the
    round trip. On the Nifty 500 run that manufactured a +0.44% one-day 'edge'
    for rsi_overbought that cleared every significance bar in the harness.

    Checked as an exact accounting identity rather than statistically, because
    a statistical version is at the mercy of whatever drift the sample happens
    to have. For every single observation, long or short:

        ret_net == sign * gross - cost

    Both legs of the benchmark comparison must obey it too.
    """
    from patterns import SHORT_SIDE

    cfg = _cfg()
    cost = cfg.costs.round_trip_bps() / 10_000.0
    obs = collect(build_panel(_synthetic(planted=0.0), cfg), cfg)

    checked_short = 0
    for key, o in obs.items():
        if o.n_signals == 0:
            continue
        sign = -1.0 if o.pattern in SHORT_SIDE else 1.0
        implied = sign * o.per_signal["gross"] - cost
        drift = (implied - o.per_signal["ret_net"]).abs().max()
        assert drift < 1e-12, (
            f"{key}: ret_net does not equal sign*gross - cost "
            f"(max deviation {drift:.2e}) -- costs are on the wrong side")
        if sign < 0:
            checked_short += 1

    assert checked_short > 0, "no short-side patterns were exercised"

    # And the direction: a short's net must sit BELOW its negated gross,
    # never above it. This is the exact comparison the bug inverted.
    for key, o in obs.items():
        if o.n_signals == 0 or o.pattern not in SHORT_SIDE:
            continue
        assert (o.per_signal["ret_net"] < -o.per_signal["gross"]).all(), (
            f"{key}: short position is being credited its costs")

    print(f"  [ok] short-side costs: ret_net == sign*gross - cost holds exactly "
          f"for all {len(obs)} pattern/horizon pairs ({checked_short} short-side)")


def main():
    print("\nHARNESS SELF-TEST")
    print("=" * 70)
    failures = []
    for fn in (test_wilson, test_point_in_time, test_no_lookahead,
               test_short_side_costs, test_planted_edge):
        try:
            fn()
        except AssertionError as e:
            failures.append(f"{fn.__name__}: {e}")
            print(f"  [FAIL] {fn.__name__}: {e}")

    print("=" * 70)
    if failures:
        print(f"{len(failures)} check(s) FAILED -- do not trust any result "
              f"from this harness until fixed.\n")
        raise SystemExit(1)
    print("All checks passed. The harness finds planted edges and refuses "
          "invented ones.\n")


if __name__ == "__main__":
    main()
