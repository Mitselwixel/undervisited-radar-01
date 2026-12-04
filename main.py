#!/usr/bin/env python3
"""Undervisited Radar — GBM-150 entry.

Reads one Roblox snapshot (games with 14 days of daily visits) and ranks the
eligible games (visits < 25000) most likely to break out past 100k visits in
the next 30 days.

Model: gradient-boosted depth-3 trees (150 trees, lr 0.08, min_leaf 20) fit
on log M, where M = future30 / (30 * last3). Breakout probability
P = 1 - Phi((log(1/ratio) - mu_logM) / sigma). Policy: rank by P desc, keep
P >= 0.15 (max 10); output [] if best P < 0.15 or (drift < 1.09 and best
P < 0.75); degenerate snapshots (<= 2 eligible) output the single best game
if its P >= 0.05.

Stdlib only. Deterministic (ties broken by game id). Never crashes: any
exception yields {"ranked": []}.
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

KEEP = 0.15        # minimum P to be picked
EMPTY = 0.15       # best P below this -> []
DRIFT_GATE = 1.09  # platform drift below this needs a very confident best pick
DRIFT_P_GATE = 0.75
DEGEN_P = 0.05     # degenerate snapshot: single best game needs P >= this
MAX_PICKS = 10
ELIGIBLE_VISITS = 25000
TARGET_VISITS = 100000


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
    req_rate = (TARGET_VISITS - visits) / 30.0
    ratio = last3 / req_rate if req_rate > 0 else 99.0
    return dict(g7=g7, g3=g3, slope=clamp(slope, -0.4, 0.6),
                slope7=clamp(slope7, -0.4, 0.6), r2=r2, spike=spike,
                last_share=last_share, fav=fav, sess=sess, age=age, hist=hist,
                vol=vol, last_chg=clamp(last_chg, -1, 1), conv=conv, mom=mom,
                l_first=math.log(first_val + 1), l_last3=math.log(last3 + 1),
                up7=up7, ratio=ratio)


def vec(f):
    return [math.log(max(f[k], 1e-3)) if k in LOGF else f[k] for k in FEATS]


def _pred1(t, x):
    # Trees serialize as JSON lists; accept lists and tuples alike.
    while isinstance(t, (list, tuple)):
        j, thr, l, r = t
        t = l if x[j] <= thr else r
    return t


def predict(base, lr, trees, x):
    s = base
    for tr in trees:
        s += lr * _pred1(tr, x)
    return s


def _unpack_weights(w):
    if isinstance(w, dict):
        base = w.get("base", w.get("init"))
        lr = w.get("lr", 0.08)
        sigma = w.get("sigma")
        trees = w.get("trees")
    else:
        base, lr, trees = w[0], w[1], w[2]
        sigma = w[3] if len(w) > 3 else None
    if sigma is None:
        sigma = 0.5601
    return base, lr, sigma, trees


def load_model():
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "weights.json")) as fh:
        w = json.load(fh)
    return _unpack_weights(w)


def drift(games):
    daily = [0.0] * 14
    for g in games:
        try:
            dv = g["daily_visits"]
        except Exception:
            continue
        for i, v in enumerate(dv[-14:]):
            daily[i] += v
    return (sum(daily[-3:]) / 3) / (sum(daily[:3]) / 3 or 1)


def rank_games(games, model):
    base, lr, sigma, trees = model
    scored = []
    for g in games:
        try:
            gid = g["id"]
            if g["visits"] >= ELIGIBLE_VISITS:
                continue
            f = feats(g)
            last3 = sum(g["daily_visits"][-3:]) / 3.0
        except Exception:
            continue
        if last3 <= 0:
            scored.append((0.0, gid))
            continue
        mu = predict(base, lr, trees, vec(f))
        need = math.log(1.0 / max(f["ratio"], 1e-6))
        p = 1.0 - norm_cdf((need - mu) / sigma)
        scored.append((p, gid))
    # Rank by P desc; ties broken by id asc for determinism.
    scored.sort(key=lambda t: (-t[0], t[1]))
    if not scored:
        return []
    if len(scored) <= 2:
        # Degenerate snapshot: single best game only, if confident enough.
        if scored[0][0] >= DEGEN_P:
            return [scored[0][1]]
        return []
    d = drift(games)
    best = scored[0][0]
    if best < EMPTY or (d < DRIFT_GATE and best < DRIFT_P_GATE):
        return []
    return [gid for p, gid in scored[:MAX_PICKS] if p >= KEEP]


def rank_snapshot(snapshot, weights):
    """Rank one snapshot dict {"games": [...]} with a weights mapping
    (as loaded from weights.json). Returns the ranked list of game ids."""
    return rank_games(snapshot["games"], _unpack_weights(weights))


def find_input_file(input_dir):
    names = sorted(n for n in os.listdir(input_dir) if n.endswith(".in"))
    if len(names) != 1:
        raise ValueError("expected exactly one .in file in input dir")
    return os.path.join(input_dir, names[0]), names[0][:-3]


def resolve(argv):
    """Return (input_path, output_path, case_id).

    Precedence: MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR env (harness driver),
    then argv[1]/argv[2] (file or directory), then /input + /output.
    """
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR")
    if len(argv) >= 3:
        inp, outp = argv[1], argv[2]
        if os.path.isdir(inp):
            in_path, cid = find_input_file(inp)
            out_path = outp if outp.endswith(".out") else os.path.join(outp, cid + ".out")
            return in_path, out_path, cid
        cid = os.path.splitext(os.path.basename(inp))[0]
        return inp, outp, cid
    if in_dir:
        in_path, cid = find_input_file(in_dir)
        return in_path, os.path.join(out_dir or "/output", cid + ".out"), cid
    if len(argv) == 2:
        # Single argv: input file, answer on stdout.
        inp = argv[1]
        if os.path.isdir(inp):
            in_path, cid = find_input_file(inp)
            return in_path, None, cid
        cid = os.path.splitext(os.path.basename(inp))[0]
        return inp, None, cid
    in_path, cid = find_input_file("/input")
    return in_path, os.path.join("/output", cid + ".out"), cid


def main(argv):
    out_path = None
    ranked = []
    try:
        in_path, out_path, _cid = resolve(argv)
        with open(in_path, "r") as fh:
            snap = json.load(fh)
        games = snap["games"]
        model = load_model()
        ranked = rank_games(games, model)
    except Exception:
        ranked = []
    payload = json.dumps({"ranked": ranked}).encode("utf-8")
    try:
        if out_path:
            with open(out_path, "wb") as fh:
                fh.write(payload)
            os.chmod(out_path, 0o644)
        else:
            sys.stdout.buffer.write(payload)
            sys.stdout.buffer.write(b"\n")
    except Exception:
        # Last resort: answer on stdout so the run still yields valid JSON.
        try:
            sys.stdout.buffer.write(payload)
            sys.stdout.buffer.write(b"\n")
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
