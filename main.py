#!/usr/bin/env python3
"""Undervisited Radar: Rank the Next Roblox Breakout.

Stdlib only. Reads a snapshot {"snapshot_date", "games": [...]} and writes
{"ranked": [...]} with at most 10 eligible game ids (visits < 25000).

Model: GBM-150 (150 depth-3 trees, lr 0.08, min_leaf 20) fitted on log M,
M = future30 / (30 * last3). Breakout probability
P = 1 - Phi((log(1/ratio) - mu_logM) / sigma), sigma = residual sd.
Policy: rank by P desc; output picks with P >= 0.15 (max 10); output []
if best P < 0.15 or (drift < 1.09 and best P < 0.75). Degenerate snapshot
(<= 2 eligible games): single best game if P >= 0.05.

Runtime: python3 -P -s /bot/main.py (no argv) reading the input dir
($MAKEFUN_INPUT_DIR, default /input), writing / writing to the output dir
($MAKEFUN_OUTPUT_DIR, default /output) as <id>.out. Local fallback:
argv[1] = input, argv[2] = output; else stdin/stdout. Never crashes: any
exception -> {"ranked": []}.
No network, no randomness, no time dependence. Deterministic (ties by id).
"""
import json
import math
import os
import sys

try:
    os.umask(0o022)
except Exception:
    pass

FEATS = ["g7", "g3", "slope", "slope7", "r2", "spike", "last_share", "fav",
         "sess", "age", "hist", "vol", "last_chg", "conv", "mom",
         "l_first", "l_last3", "up7"]
LOGF = {"fav", "sess", "age", "mom"}


def _clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def _norm_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def feats(g):
    """18 features, exact definitions from the validated analysis."""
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
    conv = sum(lg[i + 1] - 2 * lg[i] + lg[i - 1] for i in range(1, 6)) / 5 \
        if len(lg) == 7 else 0.0
    mom = (d[-1] / (tot / n)) if tot > 0 else 0.0
    nz = [v for v in d if v > 0]
    first_val = nz[0] if nz else 0
    up7 = sum(1 for i in range(max(1, n - 6), n) if d[i] >= d[i - 1] and d[i] > 0)
    req_rate = (100000 - visits) / 30.0
    ratio = last3 / req_rate if req_rate > 0 else 99.0
    return dict(g7=g7, g3=g3, slope=_clamp(slope, -0.4, 0.6),
                slope7=_clamp(slope7, -0.4, 0.6), r2=r2, spike=spike,
                last_share=last_share, fav=fav, sess=sess, age=age, hist=hist,
                vol=vol, last_chg=_clamp(last_chg, -1, 1), conv=conv, mom=mom,
                l_first=math.log(first_val + 1), l_last3=math.log(last3 + 1),
                up7=up7, ratio=ratio)


def _vec(f):
    return [math.log(max(f[k], 1e-3)) if k in LOGF else f[k] for k in FEATS]


def _pred1(t, x):
    while isinstance(t, (list, tuple)) and len(t) == 4:
        j, thr, l, r = t
        t = l if x[j] <= thr else r
    return t


def _predict(model, x):
    s = model["init"]
    lr = model["lr"]
    for tr in model["trees"]:
        s += lr * _pred1(tr, x)
    return s


def _drift(games):
    daily = [0] * 14
    for g in games:
        dv = g["daily_visits"][-14:]
        for i, v in enumerate(dv):
            daily[i] += v
    return (sum(daily[-3:]) / 3.0) / ((sum(daily[:3]) / 3.0) or 1.0)


def rank_snapshot(snap, model):
    games = snap["games"]
    dr = _drift(games)
    sigma = model["sigma"]
    scored = []
    for g in games:
        try:
            if g["visits"] >= 25000:
                continue
            f = feats(g)
            last3 = sum(g["daily_visits"][-3:]) / 3.0
            if last3 <= 0:
                scored.append((0.0, g["id"]))
                continue
            mu = _predict(model, _vec(f))
            need = math.log(1.0 / max(f["ratio"], 1e-6))
            p = 1.0 - _norm_cdf((need - mu) / sigma)
            scored.append((p, g["id"]))
        except Exception:
            continue
    if not scored:
        return []
    scored.sort(key=lambda t: (-t[0], t[1]))
    if len(scored) <= 2:
        # Degenerate snapshot (e.g. ex1): single best game if P >= 0.05.
        return [scored[0][1]] if scored[0][0] >= 0.05 else []
    best_p = scored[0][0]
    if best_p < 0.15:
        return []
    if dr < 1.09 and best_p < 0.75:
        return []
    return [gid for p, gid in scored[:10] if p >= 0.15]


def _load_model():
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "weights.json")) as fh:
        return json.load(fh)


def main():
    in_path = None
    out_path = None
    if len(sys.argv) >= 3:
        in_path, out_path = sys.argv[1], sys.argv[2]
    else:
        # Sandbox mounts: literal /input + /output under docker, stand-in
        # dirs via env vars under the process driver.
        in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
        out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
        if os.path.isdir(in_dir):
            names = [n for n in os.listdir(in_dir) if n.endswith(".in")]
            if len(names) == 1:
                cid = names[0][:-3]
                in_path = os.path.join(in_dir, names[0])
                out_path = os.path.join(out_dir, cid + ".out")
    try:
        if in_path is not None:
            with open(in_path) as fh:
                snap = json.load(fh)
        else:
            snap = json.load(sys.stdin)
        model = _load_model()
        ranked = rank_snapshot(snap, model)
    except Exception:
        ranked = []
    text = json.dumps({"ranked": ranked})
    try:
        if out_path is not None:
            with open(out_path, "w") as fh:
                fh.write(text)
            try:
                os.chmod(out_path, 0o644)
            except Exception:
                pass
        else:
            sys.stdout.write(text)
    except Exception:
        try:
            sys.stdout.write(json.dumps({"ranked": []}))
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
