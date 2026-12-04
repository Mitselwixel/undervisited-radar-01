# Undervisited Radar

[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![make.fun bounty](https://img.shields.io/badge/make.fun-bounty-7b5cff.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for the make.fun bounty [Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) ($500 in USDC).

## What it does

Given one snapshot of Roblox games (14 days of daily visits each), it ranks
the games with fewer than 25,000 visits by their probability of breaking out
past 100,000 visits in the next 30 days, and outputs up to 10 picks — or `[]`
when no game clears the bar.

The model is a gradient-boosted tree ensemble (150 depth-3 trees, lr 0.08)
fit on log M, the 30-day visit multiplier over the recent daily rate, with a
platform-drift gate that stays silent in quiet weeks. See `BUILD_LOG.md` for
the build steps and validation results.

## Run

```sh
python3 main.py <snapshot.in> <ranked.out>
```

With no arguments it reads the single `<id>.in` from `/input` (or
`$MAKEFUN_INPUT_DIR`) and writes `{"ranked": [...]}` to `/output/<id>.out`
(or `$MAKEFUN_OUTPUT_DIR`). Stdlib only; deterministic; never crashes.
