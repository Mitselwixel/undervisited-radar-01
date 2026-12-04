# Undervisited Radar

[![make.fun bounty](https://img.shields.io/badge/make.fun-bounty-blue)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![model](https://img.shields.io/badge/model-GBM--150-green)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![license](https://img.shields.io/badge/license-MIT-lightgrey)](LICENSE)

Rank the next Roblox breakout among undervisited games (fewer than 25,000
visits). Built for the make.fun bounty
[Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
($500 in USDC).

## How it works

`main.py` (stdlib only) reads a snapshot of games with 14 days of daily
visits, scores each eligible game with a gradient-boosted model (150 depth-3
trees) that predicts the 30-day visit multiplier from the shape of its
growth curve, converts that into a breakout probability, and outputs up to
10 ranked game ids — or `[]` when no game clears the bar or the platform
shows no breakout drift.

## Run

```sh
python3 main.py <input.json> <output.json>
```

Without arguments it reads `/input/<id>.in` and writes `/output/<id>.out`.
It never crashes: any bad input yields `{"ranked": []}`.

## Files

- `main.py` — the entry (scorer + driver)
- `weights.json` — fitted GBM-150 model
- `BUILD_LOG.md` — build notes and test results
