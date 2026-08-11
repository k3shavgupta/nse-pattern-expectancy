# NSE pattern screener — expectancy harness

**19 technical patterns from popular open-source NSE screeners, tested across
76 pattern/horizon combinations on Nifty 200 and Nifty 500, Jan 2018 – Jul 2026.
Zero survived on either universe.**

Measures whether the patterns that open-source NSE screeners fire on actually
predict anything, using Wilson-bounded expectancy against a same-day benchmark.

The goal is **not** to produce a screener. It is to take the ~19 patterns that
[PKScreener](https://github.com/pkjmesra/PKScreener) and
[Screeni-py](https://github.com/pranjal-joshi/Screeni-py) hand you as daily
signals and answer the question neither of them asks: *does this pattern beat
holding a random liquid stock over the same days, after costs?*

Almost always, the honest answer is no — and the reason is the same one every
time. A screener reports a win rate. In a market that drifted upward for eight
years, a win rate mostly measures the drift. Subtract a same-day benchmark and
the apparent edge disappears.

The full result tables are committed (`results.csv`, `results_n500.csv`) so the
claims below can be checked without re-running anything.

---

## 1. What it found — Jan 2018 → Jul 2026

**Nothing survived, on either universe.** 76 pattern/horizon combinations each,
0 passed. Recorded here because a negative you can trust is the entire point of
building this.

| Verdict | Nifty 200 | Nifty 500 |
|---|---|---|
| no edge (negative excess) | 42 | 47 |
| not distinguishable from noise | 23 | 13 |
| unprofitable (selects, but not past costs) | 8 | 10 |
| weak (positive, fails multiple-testing bar) | 3 | 6 |
| **SURVIVES** | **0** | **0** |

Widening from 200 to 500 names — into the smallcaps where these patterns are
usually claimed to work — made the picture slightly *worse*, not better. Median
excess return is negative at every single horizon on Nifty 500.

The best result across either run was `high_52w_breakout` at 22 days on Nifty
500: +1.41% excess, t = 1.33 on 75 independent dates. With 76 tests run, the bar
for a real 5% result is |t| > 3.41. Nothing came close.

### The one table that explains why screeners feel like they work

Nifty 500:

| pattern | h | win rate | net % | benchmark % | **excess %** | t |
|---|---|---|---|---|---|---|
| `gap_up` | 22 | **62.6%** | +2.98 | +1.80 | +1.18 | 2.23 |
| `above_200sma` | 10 | **60.9%** | +0.69 | +0.65 | **+0.04** | 0.56 |
| `golden_stack` | 10 | **60.7%** | +0.84 | +0.72 | **+0.12** | 0.93 |

A 60.9% win rate looks like a discovery. It is the Indian market going up.
Buying *any* liquid Nifty 500 stock on those same days returned 0.65%; the
pattern returned 0.69%. The entire apparent edge is the benchmark, and the
4 bps left over is indistinguishable from zero.

That win-rate column is exactly what PKScreener's `backtestSummary()` reports —
positives over positives-plus-negatives, no benchmark subtracted. It is not
wrong arithmetic. It is the wrong question.

### Costs eat the short horizons outright

Median across all patterns, Nifty 500:

| horizon | median net % | median benchmark % | median excess % |
|---|---|---|---|
| 1 day | −0.39 | −0.34 | −0.02 |
| 5 days | −0.16 | +0.02 | −0.11 |
| 10 days | +0.30 | +0.47 | −0.04 |
| 22 days | +1.50 | +1.55 | −0.07 |

At a 1-day horizon every pattern loses money, because a 43 bps round trip on
NSE delivery is most of a typical daily move. Nothing clever is happening here —
STT is 20 bps and does not care about your setup.

---

## 2. The four choices that make this different

Each one *removes* apparent edge. That is why they're here.

**Entry at the next open.** A scan run on date T's close can only be acted on at
T+1's open. Entering at T's close lets the harness trade on information it did
not have — and on a breakout day, that overnight gap *is* the edge you think
you found.

**A benchmark on the same dates.** Every result is reported net *and* as excess
over the equal-weight liquid universe on the identical dates. In a market that
drifted up for eight years, any long-only screen shows a positive return.
Subtracting the universe removes the drift and the regime; what's left is
selection skill. (Costs cancel in the excess — both legs pay them — so excess
measures selection while net measures whether it pays.)

**One observation per date.** A day where 40 stocks fire is not 40 independent
observations, it's mostly one observation about that day. Every date collapses
to a cross-sectional mean before any statistic is computed. The naive view is
printed alongside so you can see the size of the difference — up to **12
percentage points** of overstated Wilson bound in this run.

**Non-overlapping windows.** For a 22-day horizon we sample every 22nd trading
day. Daily-sampled 22-day forward returns share 21/22 of their bars; treating
them as independent inflates n by ~22× and makes any t-stat meaningless.

### Wilson lower bound

Given w wins in n trials, w/n is maximally overconfident exactly when you have
least data: 7/10 reads as "70%" when the truth could easily be 40%. The Wilson
score interval reports the lower edge instead — 7/10 becomes **0.44** — and
tightens toward the point estimate only as n grows.

The bound itself is borrowed from `indian-trading-agent`'s
`signal_performance.py`, which was right to reach for it. Three things are
changed here: that implementation tunes live strategy weights off samples as
small as 10, counts every stock-day as an independent observation, and never
subtracts a benchmark. Keeping the Wilson bound and fixing those three is most
of what this harness is.

---

## 3. Survivorship — the limitation you can't fix for free

The universe is **today's** Nifty 200 applied to 2018 data. Companies that were
in the index and then collapsed out of it are missing, so the measured benchmark
is biased *upward* and every pattern is being graded against an unfairly strong
comparison.

Direction of the bias: it makes the benchmark look better than reality, which
makes excess returns look **worse**. So it can produce a false negative, not a
false positive. Given that the result here is "nothing works", survivorship is
not what's driving it — but a pattern that scraped past the bar would need
point-in-time constituent data before you believed it. There is no free source
for that.

---

## 4. Self-test — why you should believe the negative

A harness that reports "no edge" is worthless if it would report "no edge" on
data with an edge planted in it. `python run.py selftest` checks both directions:

```
[ok] wilson: known values, monotone in n, never exceeds p-hat
[ok] point-in-time: reference level excludes the current bar (8,503 signals vs 0 if it didn't)
[ok] no-lookahead: 18 patterns on random walks, mean excess -0.028%, max |t| 1.41 < 2.99, 0 survivors
[ok] short-side costs: ret_net == sign*gross - cost holds exactly for all 19 pattern/horizon pairs (2 short-side)
[ok] planted-edge: breakout_20d recovered at +3.08% excess, t=63.6, wilson LB 99%
```

The planted-edge test builds synthetic data where breakouts genuinely do predict
the next five days, and requires the harness to find it. The no-lookahead test
runs the same 19 patterns on pure random walks and requires it to find nothing.
If either fails, no result from this repo means anything.

### The bug the harness caught in itself

The first Nifty 500 run produced exactly one survivor: `rsi_overbought` at a
1-day horizon, +0.44% net, t = 4.31, clearing every bar including the
multiple-testing threshold.

It was a bug, not an edge. Costs were being subtracted from the gross return
*before* the long/short sign was applied, so negating a short position also
negated its costs — handing every short a credit of twice the round trip, an
86 bps swing on a setup whose real gross move was about 1 bp. Fixed by returning
gross from `forward_returns()` and applying `sign * gross - cost` downstream.

`test_short_side_costs` now asserts that identity exactly, per observation,
rather than statistically — a statistical version is at the mercy of whatever
drift the sample happens to have, and the first attempt at one failed on a
long pattern for that exact reason.

Worth noting how it surfaced: the anomaly was visible *because* the harness
applies a Bonferroni bar and reports net alongside excess. A +0.44% one-day
return is not a plausible edge, and the framework made it impossible to miss.

---

## 5. Usage

```bash
python run.py fetch --universe nifty200      # download + cache (~35s, 387k rows)
python run.py run --universe nifty200        # measure everything
python run.py run --pattern breakout_20d --horizon 5
python run.py oos                            # in-sample, then one look at the tail
python run.py selftest                       # verify the harness itself
```

`config.py` holds every tunable number, deliberately in one place: the count of
knobs there is the count of ways you can overfit.

## 6. Files

| file | what it does |
|---|---|
| `config.py` | all parameters — costs, pattern knobs, evaluation rules |
| `data.py` | NSE constituent lists + Yahoo OHLCV, cached to parquet |
| `patterns.py` | 19 scanner predicates, vectorised, point-in-time safe |
| `harness.py` | forward returns, benchmark, date clustering |
| `stats.py` | Wilson bound, expectancy, Bonferroni, verdicts |
| `selftest.py` | proves the harness finds real edges and refuses fake ones |

## 7. What this does not do

It does not screen stocks, send alerts, or tell you what to buy. Bolting a
Telegram digest onto it would recreate the exact failure mode it was built to
measure — a daily list of names with no evidence attached.

It also says nothing about futures or any market outside India. This measures
NSE cash equities because that's what the source screeners cover.

## 8. Reproduce

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python run.py selftest                    # ~1 min, no network
.venv/bin/python run.py fetch --universe nifty200   # ~35s, 387k rows
.venv/bin/python run.py run   --universe nifty200   # rewrites results.csv
```

Run `selftest` first. If its five checks don't pass, nothing else in this repo
is worth reading. Prices come from Yahoo Finance via `yfinance`, so exact
figures can shift slightly as their history is revised; the committed CSVs are
the Aug 2026 run.

## License

MIT — see [LICENSE](LICENSE).
