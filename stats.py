"""
Statistics, and the verdict.

Win rate is reported here only so you can watch it fail to matter. The number
that decides anything is expectancy on the EXCESS return; the Wilson bound
exists to stop a 12-observation sample from looking like a discovery.

WILSON LOWER BOUND. Given w wins in n trials, the naive estimate w/n is
maximally overconfident at exactly the moment you have least data: 7/10 reads
as "70%" when the truth could easily be 40%. The Wilson score interval gives
the lower edge of a confidence interval on the true rate, and it collapses
toward 0.5 as n shrinks. So a pattern with 7/10 gets a lower bound near 0.39
and correctly reports nothing, while 700/1000 keeps its 0.67. This is lifted
from indian-trading-agent's signal_performance.py, which is the one genuinely
good idea in that repo.

WHERE THAT REPO GOT IT WRONG, and why this file differs:
  - it tunes live weights off samples as small as 10, which fits noise;
  - it counts every stock-day as an independent trial, so 40 stocks firing in
    one rally count as 40 wins rather than one;
  - it never subtracts a benchmark, so in a rising market every long signal
    looks predictive.
We keep the Wilson bound, cluster by date, subtract the universe, and refuse to
issue a verdict below min_dates rather than tuning anything automatically.
"""

from __future__ import annotations

import math
from typing import Dict, List

import numpy as np
import pandas as pd

from config import Config
from harness import Observations


def wilson_lower_bound(wins: int, n: int, z: float = 1.645) -> float:
    """Lower edge of the Wilson score interval. Returns 0.0 for n == 0."""
    if n <= 0:
        return 0.0
    p = wins / n
    denom = 1.0 + z * z / n
    centre = p + z * z / (2 * n)
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (centre - margin) / denom)


def _t_stat(x: np.ndarray) -> float:
    if len(x) < 2:
        return 0.0
    sd = x.std(ddof=1)
    return float(x.mean() / (sd / math.sqrt(len(x)))) if sd > 0 else 0.0


def evaluate(obs: Observations, cfg: Config) -> dict:
    ev = cfg.evaluation
    row = {
        "pattern": obs.pattern,
        "horizon": obs.horizon,
        "n_signals": obs.n_signals,
        "n_dates": obs.n_dates,
    }
    if obs.n_dates == 0:
        row.update(verdict="no signals", excess_mean=np.nan, net_mean=np.nan,
                   baseline_mean=np.nan, excess_t=np.nan, wilson_lb=np.nan,
                   win_rate=np.nan, naive_win_rate=np.nan, naive_wilson_lb=np.nan,
                   signals_per_date=np.nan)
        return row

    # Date-clustered: one observation per date, which is the honest unit.
    ex = obs.per_date["excess"].to_numpy(float)
    wins = int((ex > 0).sum())
    n = len(ex)

    # Naive stock-day view, kept only to show how much bigger it looks.
    ex_naive = obs.per_signal["excess"].to_numpy(float)
    naive_wins = int((ex_naive > 0).sum())

    row.update({
        "signals_per_date": obs.n_signals / max(n, 1),
        "net_mean": float(obs.per_date["ret_net"].mean()) * 100,
        "baseline_mean": float(obs.per_date["baseline"].mean()) * 100,
        "excess_mean": float(ex.mean()) * 100,
        "excess_median": float(np.median(ex)) * 100,
        "excess_t": _t_stat(ex),
        "win_rate": wins / n * 100,
        "wilson_lb": wilson_lower_bound(wins, n, ev.wilson_z) * 100,
        "naive_win_rate": naive_wins / max(len(ex_naive), 1) * 100,
        "naive_wilson_lb": wilson_lower_bound(naive_wins, len(ex_naive), ev.wilson_z) * 100,
    })
    return row


def _verdict(r: dict, ev, t_threshold: float) -> str:
    """Deliberately hard to pass. Five independent ways to fail.

    The two that matter most, and that neither PKScreener nor
    indian-trading-agent applies:

    NET > 0. Selection skill is not the same as profit. A pattern can beat the
    universe by 2 bps while losing 32 bps after costs -- it picks better than
    random and still bankrupts you. Both bars have to clear.

    MULTIPLE TESTING. The t threshold is Bonferroni-adjusted for how many
    pattern/horizon pairs were tested in this run, not a fixed 2.0. Testing 76
    combinations at t>2 yields ~4 false positives by construction; that is
    exactly how screener backtests manufacture a discovery.
    """
    if r["n_dates"] < ev.min_dates or r["n_signals"] < ev.min_signals:
        return "insufficient"
    if r["excess_mean"] <= 0:
        return "no edge"
    if r["net_mean"] <= 0:
        return "unprofitable"      # selects, but not past costs
    if r["wilson_lb"] <= 50.0:
        return "not distinguishable"
    if abs(r["excess_t"]) < t_threshold:
        return "weak"
    return "SURVIVES"


def evaluate_all(obs_map: Dict[str, Observations], cfg: Config) -> pd.DataFrame:
    """Verdicts are assigned only after every test is counted, because the bar
    a result must clear depends on how many results were generated."""
    rows = [evaluate(o, cfg) for o in obs_map.values()]
    measured = [r for r in rows if not pd.isna(r.get("excess_mean"))]
    thr = bonferroni_threshold(len(measured))

    for r in rows:
        r["verdict"] = ("no signals" if pd.isna(r.get("excess_mean"))
                        else _verdict(r, cfg.evaluation, thr))

    df = pd.DataFrame(rows)
    return df.sort_values(["horizon", "excess_mean"], ascending=[True, False])


def bonferroni_threshold(n_tests: int, alpha: float = 0.05) -> float:
    """Approximate two-sided t threshold once you've tested n_tests patterns.

    Testing 19 patterns x 4 horizons is 76 shots at a 5% test. You expect
    ~4 'significant' results from pure noise. This is the bar that number of
    tests actually implies -- roughly, via the normal quantile.
    """
    from statistics import NormalDist
    if n_tests <= 0:
        return 1.96
    return float(NormalDist().inv_cdf(1 - alpha / (2 * n_tests)))


def format_results(df: pd.DataFrame, cfg: Config, title: str = "RESULTS") -> str:
    if df.empty:
        return f"\n{title}\n{'=' * 100}\n  Nothing measured.\n"

    thr = bonferroni_threshold(len(df))
    L = [f"\n{title}", "=" * 100]
    L.append(f"  Costs: {cfg.costs.round_trip_bps():.0f} bps round trip"
             f"   |   Entry: next open   |   Benchmark: equal-weight liquid universe")
    L.append(f"  Multiple-testing bar: {len(df)} tests -> |t| > {thr:.2f} for a real 5% result")
    L.append("-" * 100)
    L.append(f"  {'pattern':<24}{'h':>3}{'dates':>7}{'sig':>7}"
             f"{'net%':>8}{'bench%':>8}{'excess%':>9}{'t':>7}"
             f"{'win%':>7}{'wilsonLB':>10}  verdict")
    L.append("-" * 100)

    for h in sorted(df["horizon"].unique()):
        for _, r in df[df["horizon"] == h].iterrows():
            if pd.isna(r["excess_mean"]):
                continue
            flag = "*" if abs(r["excess_t"]) > thr else " "
            L.append(
                f"  {r['pattern']:<24}{int(r['horizon']):>3}{int(r['n_dates']):>7}"
                f"{int(r['n_signals']):>7}{r['net_mean']:>8.2f}{r['baseline_mean']:>8.2f}"
                f"{r['excess_mean']:>9.2f}{r['excess_t']:>6.2f}{flag}"
                f"{r['win_rate']:>7.1f}{r['wilson_lb']:>10.1f}  {r['verdict']}"
            )
        L.append("")
    return "\n".join(L)


def format_clustering_effect(df: pd.DataFrame) -> str:
    """Show what treating every stock-day as independent would have claimed.

    This is the single biggest source of false confidence in screener
    backtests, and it is invisible unless you print it side by side.
    """
    d = df.dropna(subset=["wilson_lb"]).copy()
    if d.empty:
        return ""
    d["inflation"] = d["naive_wilson_lb"] - d["wilson_lb"]
    d = d.sort_values("inflation", ascending=False).head(10)

    L = ["\nWHAT THE NAIVE (per-stock-day) VIEW WOULD HAVE CLAIMED",
         "=" * 100,
         "  Same data, same patterns -- the only difference is counting 40 stocks",
         "  firing on one day as 40 independent observations instead of one.",
         "-" * 100,
         f"  {'pattern':<24}{'h':>3}{'obs (naive)':>14}{'dates (real)':>14}"
         f"{'naive LB':>11}{'real LB':>10}{'overstated by':>15}",
         "-" * 100]
    for _, r in d.iterrows():
        L.append(f"  {r['pattern']:<24}{int(r['horizon']):>3}{int(r['n_signals']):>14}"
                 f"{int(r['n_dates']):>14}{r['naive_wilson_lb']:>11.1f}"
                 f"{r['wilson_lb']:>10.1f}{r['inflation']:>14.1f}pp")
    return "\n".join(L)
