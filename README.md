# Undervisited Radar

[![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![make.fun bounty](https://img.shields.io/badge/make.fun-bounty-7b5cff.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Ranks the next Roblox breakout among undervisited games (fewer than 25,000
visits). Given a 14-day snapshot of daily visits, it predicts each game's
30-day growth multiplier with a gradient-boosted tree model (GBM-150,
150 depth-3 trees fitted on log future growth), converts the prediction into
a breakout probability, and returns up to 10 picks — or `[]` on quiet weeks.

Built for the make.fun bounty
[Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
($500 in USDC).

## Run

```sh
python3 main.py <input.json> <output.json>
```

Reads a snapshot `{"snapshot_date": ..., "games": [...]}` and writes
`{"ranked": [...]}` — at most 10 eligible game ids, `[]` when nothing
qualifies. Stdlib only, no network, deterministic.

## Files

- `main.py` — entry point (reads `/input`, writes `/output` when run
  without arguments; never crashes, writes `{"ranked": []}` on bad input).
- `weights.json` — fitted GBM-150 model (trees, learning rate, residual sd).
- `BUILD_LOG.md` — build steps, model, and validation results.
- `LICENSE` — MIT.
