# BUILD_LOG — Undervisited Radar (rebuild worker 2)

Built 4 Dec 2026, ~11:34–11:40 WIB, fresh under the running
`makefun record` session (recording started 11:33:24 WIB, before this
worker's session; all files below were written fresh inside it). The
previous build's first commit (886753e) was made without a recording, so
every entry file was rewritten from scratch here — no old entry file was
read. No git / record / bundle / submit was run by this worker; those are
the top level's steps.

## Build steps

1. Read the spec: `~/workspace/make-fun/work/undervisited-radar/DESIGN.md`
   plus `/tmp/uv-analysis8b.py` and `/tmp/uv-analysis8c.py` (exact 18-feature
   `feats()` and the GBM-150 split search). No entry file was read.
2. Wrote `main.py` fresh (stdlib only): reads the single `<id>.in` from
   `$MAKEFUN_INPUT_DIR`, argv[1]/argv[2], or `/input` + `/output`; writes
   `{"ranked": [...]}` to `/output/<id>.out`; loads `weights.json` relative
   to `__file__`; accepts trees as lists or tuples; umask 022, output mode
   0644; any exception yields `{"ranked": []}` and exit 0.
3. Ran `fit_gbm150.py` (full fit on the 12 kit practice snapshots):
   2325 train rows, ~31 s, init (mean logM) = -0.0748, sigma = 0.5601,
   wrote `weights.json` (31772 bytes, 150 trees).
4. The fit script's self-check needed `rank_snapshot(snapshot, weights)`,
   which the first `main.py` draft lacked (AttributeError, weights already
   written). Added it plus a shared `_unpack_weights` helper, rewrote
   `main.py` in full, re-ran the fit: exit 0, same weights (deterministic
   fit), self-check 92/100 (see below).
5. Wrote `LICENSE` (MIT text, by hand), `README.md` (short, 3 live
   shields.io badges + bounty link), `owner.json` and `.makefun/owner.json`
   (wallet `8A1pv57qQooPV2F1otkS2tziivnnV8b4o5sfReeFwd5K`).
6. Ran the synthetic scenario harness (`/tmp/uv-synth2.py`): 13/13 PASS.
7. Ran kit dev grading (`grade-local --driver process --worktree`) with a
   `/tmp/bin/python3.13` shim pointing at this VM's python3.12.3 (no
   python3.13/docker on the VM; entry is stdlib-only): 92/100.
8. Ran a direct timing/determinism sweep (`/tmp/uv-timing.py`): worst case
   0.309 s, all 13 cases byte-identical across two runs.
9. Ran `makefun check --kit <kit> --repo <entry>`: 5 passed, 0 failed,
   16 skipped (transcript gate runs at submission), 5 items checked at
   submission (repo public / owner / created-after-open / commit pushed /
   duplicate snapshot — pending the new commit + push).

## Model

- GBM-150: 150 depth-3 trees, learning rate 0.08, min_leaf 20, fit on
  log M where M = future30 / (30 * last3). 18 shape features per game
  (growth, log-linear slope/R², spike share, favorites, session length,
  age, history, volatility, momentum, first/last-3d levels, up-days).
- Breakout probability P = 1 - Phi((log(1/ratio) - mu_logM) / sigma),
  sigma = 0.5601 (residual sd of the full fit).
- Policy: rank by P desc (ties by id); keep P >= 0.15, max 10 picks;
  output [] if best P < 0.15 or (platform drift < 1.09 and best P < 0.75);
  degenerate snapshots (<= 2 eligible games) output the single best game
  only if its P >= 0.05. No threshold was re-tuned in this rebuild.

## Validation results

### Kit dev set (grade-local, official checker; also reproduced by direct runs)

| case | score | bar | points |
|------|-------|-----|--------|
| ex1  | 1.000 | 1.0 | 4/4 |
| p01  | 0.390 | 0.4 | 0/8 |
| p02  | 0.613 | 0.4 | 8/8 |
| p03  | 0.448 | 0.4 | 8/8 |
| p04  | 0.553 | 0.4 | 8/8 |
| p05  | 0.553 | 0.4 | 8/8 |
| p06  | 0.588 | 0.4 | 8/8 |
| p07  | 0.553 | 0.4 | 8/8 |
| p08  | 0.756 | 0.4 | 8/8 |
| p09  | 0.413 | 0.4 | 8/8 |
| p10  | 1.000 | 0.4 | 8/8 |
| p11  | 1.000 | 0.4 | 8/8 |
| p12  | 1.000 | 0.4 | 8/8 |
| **total** | | | **92/100** |

L1 regrade reproduced byte for byte. Compressed repo size 13472 bytes
(48339 bytes over 7 files) — well under the 1 MiB cap.

Note on p01: 0.390 vs the 0.4 bar is the known in-sample full-fit quirk
(the LOO pipeline scores 96/96 on the same policy; DESIGN.md forbids
re-tuning thresholds on practice, so it is reported as-is).

### Synthetic scenarios a–j (all PASS, 13/13)

- a. Genuine breakout (100→1000/day, fav 8%, sess 18): P = 0.815, picked #1.
- b. One-day spike (flat 200/day + one 5000 day): P = 0.000, not picked.
- c. Flat game (300/day): P = 0.000, not picked.
- d. New launch (age 2, 2 days of 1200/day): P = 0.111 < 0.15, not picked.
- e. Ineligible grower (30000 visits, steep growth): never in output; the
  eligible twin grower (P = 0.815) is picked instead.
- f. Viral week (drift 1.595, 12 steady growers): 10 picks, all growers.
- g. Quiet week (drift 1.000, all flat): [].
- h. Degenerate: single eligible grower + 1 ineligible → ['gA']; empty
  snapshot → []; single eligible flat game (P = 0.000) → [].
- i. Garbage input (not JSON / missing keys): {"ranked": []}, exit 0.
- j. Weak steady grower (50→300/day, visits 3000): P = 0.042, not picked.

Timing: slowest synthetic run 0.187 s; slowest practice run 0.309 s
(cap 2 s, target < 1 s). Determinism: every case byte-identical across
two runs (synthetic + practice sweep + grade-local's two executions).

## Files (repo)

- `main.py` (9307 bytes), `weights.json` (31772 bytes),
  `LICENSE` (1068 bytes), `README.md` (1399 bytes),
  `BUILD_LOG.md` (this file), `owner.json` (59 bytes),
  `.makefun/owner.json` (59 bytes). No `__pycache__` in the repo
  (all runs used PYTHONDONTWRITEBYTECODE=1).
