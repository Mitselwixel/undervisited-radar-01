#!/usr/bin/env python3
"""Undervisited Radar: Rank the Next Roblox Breakout.

Pure-stdlib entry. Loads a fitted GBM-150 (weights.json, next to this file),
scores each eligible game (visits < 25000) with a breakout probability
P = 1 - Phi((log(1/ratio) - mu_logM) / sigma) and ranks by P desc.

Driver: reads the snapshot from MAKEFUN_INPUT_DIR (single <id>.in file),
or argv[1]/argv[2], or /input + /output; writes {"ranked": [...]} to
<id>.out in the output dir. Never crashes: any exception yields
{"ranked": []}. Deterministic, no network, no randomness, no time use.
"""

import json
import math
import os
import sys

os.umask(0o022)

FEATS = ["g7", "g3", "slope", "slope7", "r2", "spike", "last_share", "fav",
         "sess", "age", "hist", "vol", "last_chg", "conv", "mom",
         "l_first", "l_last3", "up7"]
LOGF = {"fav", "sess", "age", "mom"}

P_KEEP = 0.15
P_EMPTY = 0.15
DRIFT_GATE = 1.09
P_GATE = 0.75
DEGEN_MAX = 2
DEGEN_P = 0.05
MAX_PICKS = 10
ELIGIBLE_VISITS = 25000


def clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def norm_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def feats(g):
    d = g["daily_visits"]
    n = len(d)
    visits = g["visits"]
    tot = sum(d)
    last3 = sum(d[-3:]) / 3.0
    last7 = sum(d[-7:]) / 7.0
    prev7 = sum(d[:-7]) / max(1, n - 7) if n > 7 else last7
    prev3 = sum(d[-6:-3]) / 3.0 if n >= 6 else sum(d[:-3]) / max(1, n - 3)
    g7 = math.log((last7 + 1) / (max(prev7, 0.2 * last7) + 1))
    g3 = math.log((last3 + 1) / (max(prev3, 0.2 * last3) + 1))
    pts = [(i, math.log(v + 1)) for i, v in enumerate(d) if v > 0]
    if len(pts) >= 3:
        mx = sum(p[0] for p in pts) / len(pts)
        my = sum(p[1] for p in pts) / len(pts)
        var = sum((p[0] - mx) ** 2 for p in pts)
        cov = sum((p[0] - mx) * (p[1] - my) for p in pts)
        slope = cov / var if var else 0.0
        ss_tot = sum((p[1] - my) ** 2 for p in pts)
        ss_res = sum((p[1] - (my + slope * (p[0] - mx))) ** 2 for p in pts)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
    else:
        slope, r2 = 0.0, 0.0
    pts7 = [(i, math.log(v + 1)) for i, v in enumerate(d[-7:]) if v > 0]
    if len(pts7) >= 3:
        mx = sum(p[0] for p in pts7) / len(pts7)
        my = sum(p[1] for p in pts7) / len(pts7)
        var = sum((p[0] - mx) ** 2 for p in pts7)
        slope7 = sum((p[0] - mx) * (p[1] - my) for p in pts7) / var if var else 0.0
    else:
        slope7 = 0.0
    spike = (max(d) / tot) if tot > 0 else 0.0
    last_share = (d[-1] / tot) if tot > 0 else 0.0
    fav = g["favorites"] / visits if visits > 0 else 0.0
    sess = g["avg_session_min"]
    age = g["days_since_release"]
    hist = sum(1 for v in d if v > 0)
    lds = [math.log(d[i] + 1) - math.log(d[i - 1] + 1) for i in range(1, n)
           if d[i] > 0 and d[i - 1] > 0]
    if len(lds) >= 3:
        mlds = sum(lds) / len(lds)
        vol = (sum((x - mlds) ** 2 for x in lds) / len(lds)) ** 0.5
    else:
        vol = 0.0
    last_chg = lds[-1] if lds else 0.0
    lg = [math.log(v + 1) for v in d[-7:]]
    conv = sum(lg[i + 1] - 2 * lg[i] + lg[i - 1] for i in range(1, 6)) / 5 if len(lg) == 7 else 0.0
    mom = (d[-1] / (tot / n)) if tot > 0 else 0.0
    nz = [v for v in d if v > 0]
    first_val = nz[0] if nz else 0
    up7 = sum(1 for i in range(max(1, n - 6), n) if d[i] >= d[i - 1] and d[i] > 0)
    req_rate = (100000 - visits) / 30.0
    ratio = last3 / req_rate if req_rate > 0 else 99.0
    return dict(g7=g7, g3=g3, slope=clamp(slope, -0.4, 0.6),
                slope7=clamp(slope7, -0.4, 0.6), r2=r2, spike=spike,
                last_share=last_share, fav=fav, sess=sess, age=age, hist=hist,
                vol=vol, last_chg=clamp(last_chg, -1, 1), conv=conv, mom=mom,
                l_first=math.log(first_val + 1), l_last3=math.log(last3 + 1),
                up7=up7, ratio=ratio)


def vec(f):
    return [math.log(max(f[k], 1e-3)) if k in LOGF else f[k] for k in FEATS]


def _unpack_weights(weights):
    if isinstance(weights, dict):
        return weights["init"], weights["lr"], weights["trees"], weights["sigma"]
    init, lr, trees, sigma = weights
    return init, lr, trees, sigma


def _pred1(t, x):
    while isinstance(t, (list, tuple)):
        j, thr, l, r = t
        t = l if x[j] <= thr else r
    return t


def _predict(init, lr, trees, x):
    s = init
    for tr in trees:
        s += lr * _pred1(tr, x)
    return s


def _valid_game(g):
    """True iff g carries every field rank_snapshot needs, with sane types.

    One malformed game must never sink the whole case: callers skip games
    that fail this check instead of letting feats() raise on a missing key.
    """
    if not isinstance(g, dict):
        return False
    if not isinstance(g.get("id"), str) or not g["id"]:
        return False
    if not isinstance(g.get("visits"), (int, float)) or isinstance(g.get("visits"), bool):
        return False
    d = g.get("daily_visits")
    if not isinstance(d, list) or not d:
        return False
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in d):
        return False
    if not isinstance(g.get("favorites"), (int, float)):
        return False
    if not isinstance(g.get("avg_session_min"), (int, float)):
        return False
    if not isinstance(g.get("days_since_release"), (int, float)):
        return False
    return True


def _drift(games):
    daily = [0] * 14
    for g in games:
        d = g.get("daily_visits") if isinstance(g, dict) else None
        if not isinstance(d, list):
            continue
        for i, v in enumerate(d[-14:]):
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                daily[i] += v
    first = sum(daily[:3]) / 3.0
    last = sum(daily[-3:]) / 3.0
    return last / first if first > 0 else 1.0


def rank_snapshot(snapshot, weights):
    init, lr, trees, sigma = _unpack_weights(weights)
    games = snapshot["games"]
    scored = []
    for g in games:
        if not _valid_game(g):
            continue
        if g["visits"] >= ELIGIBLE_VISITS:
            continue
        f = feats(g)
        last3 = sum(g["daily_visits"][-3:]) / 3.0
        if last3 <= 0:
            scored.append((0.0, g["id"]))
            continue
        mu = _predict(init, lr, trees, vec(f))
        need = math.log(1.0 / max(f["ratio"], 1e-6))
        p = 1.0 - norm_cdf((need - mu) / sigma)
        scored.append((p, g["id"]))
    scored.sort(key=lambda t: (-t[0], t[1]))
    if not scored:
        return []
    drift = _drift(games)
    if len(scored) <= DEGEN_MAX:
        if scored[0][0] >= DEGEN_P:
            return [scored[0][1]]
        return []
    best = scored[0][0]
    if best < P_EMPTY or (drift < DRIFT_GATE and best < P_GATE):
        return []
    return [gid for p, gid in scored[:MAX_PICKS] if p >= P_KEEP]


def _load_weights():
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "weights.json")) as fh:
        return json.load(fh)


def _write_output(out_path, ranked):
    data = json.dumps({"ranked": ranked}, separators=(",", ":")).encode()
    fd = os.open(out_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        os.write(fd, data)
    finally:
        os.close(fd)


def main(argv):
    out_path = None
    try:
        in_dir = os.environ.get("MAKEFUN_INPUT_DIR")
        out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR")
        if in_dir and out_dir:
            names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
            if len(names) != 1:
                raise ValueError("expected exactly one .in file")
            name = names[0]
            out_path = os.path.join(out_dir, name[:-3] + ".out")
            with open(os.path.join(in_dir, name)) as fh:
                snap = json.load(fh)
        elif len(argv) >= 3:
            out_path = argv[2]
            with open(argv[1]) as fh:
                snap = json.load(fh)
        else:
            in_dir, out_dir = "/input", "/output"
            names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
            if len(names) != 1:
                raise ValueError("expected exactly one .in file")
            name = names[0]
            out_path = os.path.join(out_dir, name[:-3] + ".out")
            with open(os.path.join(in_dir, name)) as fh:
                snap = json.load(fh)
        weights = _load_weights()
        ranked = rank_snapshot(snap, weights)
        _write_output(out_path, ranked)
    except Exception:
        try:
            if out_path:
                _write_output(out_path, [])
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
