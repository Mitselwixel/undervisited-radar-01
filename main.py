#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Model: GBM-150 (150 depth-3 trees, lr 0.08, min_leaf 20) distilled from a
kNN-15 ranker, trained on 12 practice snapshots. Target log M where
M = future30 / (30 * last3). Breakout probability
P = 1 - Phi((log(1/ratio) - mu_logM) / sigma), sigma = residual sd.
Policy: rank by P desc, output picks with P >= 0.15 (max 10); output []
if best P < 0.15 or (drift < 1.09 and best P < 0.75). Degenerate snapshot
(<= 2 eligible games): single best game if its P >= 0.05.

Stdlib only. Deterministic, no network, no randomness, no time use.
Reads /input (exactly one <id>.in), writes {"ranked": [...]} to
/output/<id>.out. Local fallback: argv[1] = input path, argv[2] = output.
On any exception, writes {"ranked": []} and exits 0.
"""
import json
import math
import os
import sys

FEATS = ["g7", "g3", "slope", "slope7", "r2", "spike", "last_share", "fav",
         "sess", "age", "hist", "vol", "last_chg", "conv", "mom",
         "l_first", "l_last3", "up7"]
LOGF = {"fav", "sess", "age", "mom"}


def clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def norm_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) \
        and math.isfinite(x)


def _valid_game(g):
    """Per-game validation: a corrupt game is skipped before feats() so one
    bad record can never fail a whole case. Mirrors the fields feats() needs."""
    if not isinstance(g, dict):
        return False
    if not isinstance(g.get("id"), str) or not g["id"]:
        return False
    for k in ("visits", "favorites", "avg_session_min", "days_since_release"):
        if not _is_num(g.get(k)):
            return False
    d = g.get("daily_visits")
    if not isinstance(d, list) or len(d) < 1:
        return False
    if not all(_is_num(v) and v >= 0 for v in d):
        return False
    return True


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
    """Accept trees stored as lists or tuples (JSON round-trip gives lists)."""
    trees = weights["trees"]
    lr = float(weights["lr"])
    init = float(weights["init"])
    sigma = float(weights["sigma"])
    return trees, lr, init, sigma


def _pred1(t, x):
    while isinstance(t, (list, tuple)):
        j, thr, l, r = t
        t = l if x[j] <= thr else r
    return t


def _predict(trees, lr, init, x):
    s = init
    for tr in trees:
        s += lr * _pred1(tr, x)
    return s


def _drift(games):
    """Platform drift: (sum of all games' daily visits, last-3d mean) /
    (first-3d mean). Guarded: corrupt records are skipped and a zero
    first-window mean yields the neutral value 1.0."""
    daily = [0.0] * 14
    for g in games:
        d = g.get("daily_visits") if isinstance(g, dict) else None
        if not isinstance(d, list):
            continue
        for i, v in enumerate(d[-14:]):
            if _is_num(v):
                daily[i] += v
    first = sum(daily[:3]) / 3.0
    last = sum(daily[-3:]) / 3.0
    if first <= 0:
        return 1.0
    return last / first


def rank_snapshot(snapshot, weights):
    try:
        trees, lr, init, sigma = _unpack_weights(weights)
    except Exception:
        return []
    if not isinstance(snapshot, dict):
        return []
    games = snapshot.get("games")
    if not isinstance(games, list):
        return []
    valid = [g for g in games if _valid_game(g)]
    eligible = [g for g in valid if g["visits"] < 25000]
    if not eligible:
        return []
    drift = _drift(valid)
    scored = []
    for g in eligible:
        try:
            f = feats(g)
            last3 = sum(g["daily_visits"][-3:]) / 3.0
            if last3 <= 0:
                continue
            mu = _predict(trees, lr, init, vec(f))
            need = math.log(1.0 / max(f["ratio"], 1e-6))
            if sigma > 0:
                p = 1.0 - norm_cdf((need - mu) / sigma)
            else:
                p = 1.0 if mu > need else 0.0
            scored.append((p, g["id"]))
        except Exception:
            continue
    if not scored:
        return []
    scored.sort(key=lambda t: (-t[0], t[1]))
    if len(eligible) <= 2:
        return [scored[0][1]] if scored[0][0] >= 0.05 else []
    best_p = scored[0][0]
    if best_p < 0.15:
        return []
    if drift < 1.09 and best_p < 0.75:
        return []
    return [gid for p, gid in scored[:10] if p >= 0.15]


def _load_weights():
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "weights.json")) as fh:
        return json.load(fh)


def _write_output(path, ranked):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        os.write(fd, json.dumps({"ranked": ranked},
                                 separators=(",", ":")).encode("utf-8"))
    finally:
        os.close(fd)


def _resolve_paths(argv):
    """Return (input_path, output_path) or (None, None) if no input found."""
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR")
    if in_dir and out_dir:
        names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
        if not names:
            return None, None
        cid = names[0][:-3]
        return (os.path.join(in_dir, names[0]),
                os.path.join(out_dir, cid + ".out"))
    if len(argv) >= 3:
        return argv[1], argv[2]
    names = sorted(n for n in os.listdir("/input") if n.endswith(".in"))
    if not names:
        return None, None
    cid = names[0][:-3]
    return (os.path.join("/input", names[0]),
            os.path.join("/output", cid + ".out"))


def main(argv):
    os.umask(0o022)
    out_path = None
    try:
        in_path, out_path = _resolve_paths(argv)
        if in_path is None:
            return 0
        with open(in_path) as fh:
            snapshot = json.load(fh)
        weights = _load_weights()
        ranked = rank_snapshot(snapshot, weights)
    except Exception:
        ranked = []
    try:
        if out_path is not None:
            _write_output(out_path, ranked)
    except Exception:
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
