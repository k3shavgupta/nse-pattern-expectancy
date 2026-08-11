#!/usr/bin/env python
"""
CLI.

    python run.py fetch                    # download + cache universe and prices
    python run.py run                      # measure every pattern, full sample
    python run.py run --pattern breakout_20d --horizon 5
    python run.py oos                      # in-sample vs out-of-sample
    python run.py selftest                 # prove the harness isn't lying

Use --help on any subcommand.
"""

from __future__ import annotations

import argparse
import sys

import pandas as pd

from config import Config
from data import load_prices, load_universe
from harness import build_panel, collect, split_observations
from patterns import REGISTRY
from stats import evaluate_all, format_clustering_effect, format_results

pd.set_option("display.width", 140)
pd.set_option("display.max_columns", 40)


def _load(cfg: Config, refresh: bool = False):
    symbols = load_universe(cfg.universe, refresh=refresh)
    print(f"[+] universe {cfg.universe}: {len(symbols)} symbols")
    prices = load_prices(symbols, cfg.start, cfg.end, refresh=refresh)
    span = f"{prices['date'].min():%Y-%m-%d} -> {prices['date'].max():%Y-%m-%d}"
    print(f"[+] prices: {len(prices):,} rows, {prices['symbol'].nunique()} symbols, {span}")
    return prices


def cmd_fetch(args):
    cfg = Config(universe=args.universe, start=args.start)
    _load(cfg, refresh=True)
    print("[+] cached to data/")


def cmd_run(args):
    cfg = Config(universe=args.universe, start=args.start)
    if args.horizon:
        cfg.evaluation.horizons = [args.horizon]

    prices = _load(cfg)
    pn = build_panel(prices, cfg)
    names = [args.pattern] if args.pattern else None
    if args.pattern and args.pattern not in REGISTRY:
        sys.exit(f"unknown pattern {args.pattern!r}; have:\n  " + "\n  ".join(REGISTRY))

    print(f"[+] measuring {len(names or REGISTRY)} patterns "
          f"x {len(cfg.evaluation.horizons)} horizons...")
    obs = collect(pn, cfg, names)
    df = evaluate_all(obs, cfg)

    print(format_results(df, cfg, "FULL SAMPLE"))
    print(format_clustering_effect(df))

    survivors = df[df["verdict"] == "SURVIVES"]
    print(f"\n  {len(survivors)} of {len(df)} pattern/horizon combinations survived.")
    if survivors.empty:
        print("  That is the expected result. A negative you can trust is worth more")
        print("  than a positive you can't.")

    if args.csv:
        df.to_csv(args.csv, index=False)
        print(f"  written: {args.csv}")


def cmd_oos(args):
    """Tune-then-verify. Anything that survives in-sample gets exactly one look
    at the held-out tail, and that look is not repeated."""
    cfg = Config(universe=args.universe, start=args.start)
    prices = _load(cfg)
    pn = build_panel(prices, cfg)
    obs = collect(pn, cfg)

    is_obs = {k: split_observations(v, cfg.evaluation.in_sample_frac)[0] for k, v in obs.items()}
    oos_obs = {k: split_observations(v, cfg.evaluation.in_sample_frac)[1] for k, v in obs.items()}

    is_df = evaluate_all(is_obs, cfg)
    oos_df = evaluate_all(oos_obs, cfg)

    print(format_results(is_df, cfg, f"IN SAMPLE (first {cfg.evaluation.in_sample_frac:.0%})"))

    picks = is_df[is_df["verdict"] == "SURVIVES"][["pattern", "horizon"]]
    if picks.empty:
        print("\n  Nothing survived in-sample. There is nothing to take out-of-sample,")
        print("  which is itself the answer.")
        return

    merged = oos_df.merge(picks, on=["pattern", "horizon"], how="inner")
    print(format_results(merged, cfg, "OUT OF SAMPLE (in-sample survivors only)"))

    held = merged[merged["excess_mean"] > 0]
    print(f"\n  {len(held)} of {len(merged)} in-sample survivors kept a positive "
          f"excess out-of-sample.")


def cmd_selftest(args):
    from selftest import main as selftest_main
    selftest_main()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--universe", default="nifty200",
                       choices=["nifty50", "nifty100", "nifty200", "nifty500"])
        p.add_argument("--start", default="2018-01-01")
        return p

    common(sub.add_parser("fetch", help="download and cache data")).set_defaults(fn=cmd_fetch)

    p_run = common(sub.add_parser("run", help="measure patterns"))
    p_run.add_argument("--pattern", help="single pattern (default: all)")
    p_run.add_argument("--horizon", type=int, help="single horizon in trading days")
    p_run.add_argument("--csv", help="write the full results table here")
    p_run.set_defaults(fn=cmd_run)

    common(sub.add_parser("oos", help="in-sample vs out-of-sample")).set_defaults(fn=cmd_oos)
    sub.add_parser("selftest", help="verify the harness itself").set_defaults(fn=cmd_selftest)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
