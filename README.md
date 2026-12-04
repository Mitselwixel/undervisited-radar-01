# Undervisited Radar

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3](https://img.shields.io/badge/python-3-blue.svg)](https://www.python.org/)
[![make.fun bounty](https://img.shields.io/badge/make.fun-bounty-orange.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Ranks the next Roblox breakout among undervisited games (fewer than 25,000
visits). A gradient-boosted model (150 depth-3 trees, fitted offline on 12
practice snapshots) predicts each game's 30-day visit multiplier from the
shape of its 14-day daily-visits curve, converts it to a breakout
probability, and outputs up to 10 ranked game ids — or `[]` when no game
clears the bar.

Built for the make.fun bounty
[Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
($500 in USDC).

## Run

```sh
python3 main.py <snapshot.in> <ranked.out>
```

`main.py` reads a snapshot (`{"snapshot_date": ..., "games": [...]}`) and
writes `{"ranked": [...]}`. It also supports the harness layout
(`MAKEFUN_INPUT_DIR` / `MAKEFUN_OUTPUT_DIR`, or `/input` + `/output`).
Stdlib only — no network, no randomness, deterministic output.

## Files

- `main.py` — entry point (features, GBM inference, ranking policy)
- `weights.json` — fitted GBM-150 model (init, learning rate, trees, sigma)
- `BUILD_LOG.md` — build notes and test results
- `LICENSE` — MIT
