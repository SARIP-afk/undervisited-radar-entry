#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot JSON ({"snapshot_date": ..., "games": [...]}) and
writes {"ranked": [up to 10 game ids]} of the eligible games
(visits < 25,000) most likely to reach 100,000 visits within 30 days.

Model: a logistic regression over 28 per-game features plus three
week-level features shared by the whole snapshot, fitted on the 12
public practice snapshots (leave-one-snapshot-out CV mean DCG 0.572,
9/12 passing at bar 0.4). A week gate outputs an empty list when the
platform-wide drift and the median eligible-game growth both point to
a no-breakout week. Pure stdlib, deterministic, no randomness.
"""

import json
import math
import os
import sys

INTERCEPT = -6.1938

WEIGHTS = [
    0.5366, 0.3661, -0.308, -0.2262, -0.0784, -0.2386, -1.0838, 0.127,
    0.5445, 0.7508, -0.0841, -0.5073, 0.127, -2.1915, -0.0249, 0.2579,
    0.1183, 0.6171, 0.2443, 0.6746, 0.1669, -0.81, 0.127, 0.0356,
    0.0008, -0.3039, 0.4934, 1.3989,
]

MU = [
    4.7122, 4.6248, 0.1791, 0.1235, -0.0076, 1.0823, 0.6016, 8.0603,
    11.447, -2.9895, 13.8987, 3.6517, 0.8523, 2.1344, 0.1427, 0.3186,
    0.1983, 0.1559, 0.2985, 0.0885, 12.3766, 0.897, 0.8523, -14.0665,
    3.2894, -1.9468, 0.0955, 4.7275,
]

SD = [
    1.5461, 1.5022, 0.4147, 0.2043, 0.6776, 1.9301, 1.7135, 1.315,
    0.0715, 0.5263, 7.7481, 1.4809, 0.2877, 2.7336, 0.1788, 0.2747,
    0.1625, 0.1728, 0.0474, 0.4033, 102.2566, 0.2198, 0.2877, 5.2467,
    2.2255, 0.9432, 0.2939, 1.571,
]


def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def median(xs):
    s = sorted(xs)
    m = len(s)
    if m == 0:
        return 0.0
    if m % 2:
        return float(s[m // 2])
    return (s[m // 2 - 1] + s[m // 2]) / 2.0


def slope(vals):
    """Least-squares slope of log(x+1) vs day index; 0 if len < 2."""
    m = len(vals)
    if m < 2:
        return 0.0
    ys = [math.log(x + 1.0) for x in vals]
    tbar = (m - 1) / 2.0
    ybar = sum(ys) / m
    num = 0.0
    den = 0.0
    for t, y in enumerate(ys):
        dt = t - tbar
        num += dt * (y - ybar)
        den += dt * dt
    return num / den if den else 0.0


def week_split(d):
    """(last, prior) daily-visit windows for the week features.

    7/7 split when 14 days are present, else a half split.
    """
    n = len(d)
    if n >= 14:
        return d[-7:], d[-14:-7]
    h = n // 2
    return d[h:], d[:h]


def week_features(games, eligible):
    """drift, mg, strong — same for every game in the snapshot."""
    if not eligible:
        # Neutral week: the gate's z is negative, so rank() yields [].
        return 1.0, 1.0, 0.0
    last_total = 0.0
    prior_total = 0.0
    for g in games:
        last, prior = week_split(g["_d"])
        last_total += sum(last)
        prior_total += sum(prior)
    drift = last_total / max(prior_total, 1.0)

    ratios = []
    strong_hits = 0
    for g in eligible:
        last, prior = week_split(g["_d"])
        s_last = sum(last)
        s_prior = sum(prior)
        ratios.append(s_last / max(s_prior, 1.0))
        if s_last > 3.0 * max(s_prior, 1.0):
            strong_hits += 1
    if ratios:
        mg = median(ratios)
        strong = strong_hits / len(ratios)
    else:
        mg = 1.0
        strong = 0.0
    return drift, mg, strong


def game_features(g, drift, mg, strong):
    """The 28 features, in the fitted order."""
    d = g["_d"]
    n = len(d)
    v = g["_v"]
    favr = g["_favr"]
    sess = g["_sess"]
    dsr = g["_dsr"]

    last7 = d[-min(7, n):] if n else []
    r7 = mean(last7)
    p7 = mean(d[max(0, n - 14):n - 7]) if n > 7 else r7

    last3 = d[-3:] if n else []
    r3 = mean(last3)
    p3 = mean(d[max(0, n - 6):n - 3]) if n > 3 else r3

    slope7 = slope(last7)
    slope14 = slope(d)
    slope3 = slope(last3)

    nonzero = sum(1 for x in d if x > 0)
    first_nz = next((i for i, x in enumerate(d) if x > 0), None)
    days_live = (n - first_nz) if first_nz is not None else n

    seg = last7
    med = median(seg)
    thresh = 0.5 * max(med, 1.0)
    consist = (sum(1 for x in seg if x > thresh) / len(seg)) if seg else 0.0

    nz_vals = [x for x in d if x > 0]
    if len(nz_vals) <= 2:
        log_std = 0.0
    else:
        logs = [math.log(x + 1.0) for x in nz_vals]
        m = sum(logs) / len(logs)
        log_std = math.sqrt(sum((y - m) ** 2 for y in logs) / len(logs))

    prev3 = d[max(0, n - 4):n - 1] if n >= 2 else []
    prev_mean = mean(prev3) if prev3 else 1.0
    last_day = d[-1] if n else 0.0
    dmax = max(d) if d else 0.0
    dsum = sum(d)

    log_favr = math.log(favr + 0.005)
    log_r3 = math.log1p(r3)

    return [
        log_r3,                                   # 0
        math.log1p(r7),                           # 1
        slope7,                                   # 2
        slope14,                                  # 3
        slope3 - slope7,                          # 4
        math.log(max(r7, 1.0) / max(p7, 1.0)),    # 5
        math.log(max(r3, 1.0) / max(p3, 1.0)),    # 6
        math.log1p(v),                            # 7
        math.log(max(100000.0 - v, 1.0)),         # 8
        log_favr,                                 # 9
        sess,                                     # 10
        math.log1p(dsr),                          # 11
        nonzero / n if n else 0.0,                # 12
        dmax / max(r3, 1.0),                      # 13
        last_day / max(dsum, 1.0),                # 14
        log_std,                                  # 15
        math.log(max(drift, 1e-9)),               # 16
        math.log(max(mg, 1e-9)),                  # 17
        strong,                                   # 18
        math.log(max(r3, 1.0) / max(r7, 1.0)),    # 19
        last_day / max(prev_mean, 1.0),           # 20
        consist,                                  # 21
        days_live / n if n else 0.0,              # 22
        log_r3 * log_favr,                        # 23
        log_r3 * sess / 20.0,                     # 24
        log_favr * sess / 20.0,                   # 25
        1.0 if days_live <= 3 else 0.0,           # 26
        math.log1p(last_day),                     # 27
    ]


def predict(feats):
    z = INTERCEPT
    for w, mu, sd, x in zip(WEIGHTS, MU, SD, feats):
        z += w * (x - mu) / sd
    return sigmoid(z)


def rank(snapshot):
    if not isinstance(snapshot, dict):
        snapshot = {}
    games = snapshot.get("games")
    if not isinstance(games, list):
        games = []
    parsed = []
    for g in games:
        if not isinstance(g, dict):
            continue
        if g.get("id") is None or g.get("visits") is None:
            continue
        try:
            v = float(g["visits"])
        except (TypeError, ValueError):
            continue
        d = g.get("daily_visits") or []
        if not isinstance(d, list):
            d = []
        try:
            d = [float(x) for x in d][-14:]
            fav = float(g.get("favorites") or 0)
            sess = float(g.get("avg_session_min") or 0)
            dsr = float(g.get("days_since_release") or 1)
        except (TypeError, ValueError):
            continue
        parsed.append({
            "id": g.get("id"),
            "_d": d,
            "_v": v,
            "_favr": fav / max(v, 1.0),
            "_sess": sess,
            "_dsr": dsr,
        })
    eligible = [g for g in parsed if g["_v"] < 25000]
    if not eligible:
        return []

    drift, mg, strong = week_features(parsed, eligible)
    z = (drift - 1.075) / 0.03 + (mg - 1.02) / 0.03
    if z < 0:
        return []  # likely a no-breakout week

    scored = []
    for g in eligible:
        p = predict(game_features(g, drift, mg, strong))
        scored.append((g["id"], p))

    if len(scored) == 1:
        gid, p = scored[0]
        return [gid] if p > 0.05 else []

    expected = sum(p for _, p in scored)
    k = max(2, min(10, round(expected)))
    scored.sort(key=lambda t: (-t[1], t[0]))
    return [gid for gid, _ in scored[:k]]


def find_input():
    if len(sys.argv) > 1:
        return sys.argv[1]
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    ins = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    if not ins:
        raise SystemExit("no .in file found in " + in_dir)
    return os.path.join(in_dir, ins[0])


def main():
    in_path = find_input()
    with open(in_path, "r", encoding="utf-8") as f:
        snapshot = json.load(f)
    ranked = rank(snapshot)

    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.basename(in_path)
    stem = base[:-3] if base.endswith(".in") else os.path.splitext(base)[0]
    out_path = os.path.join(out_dir, stem + ".out")
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps({"ranked": ranked}) + "\n")


if __name__ == "__main__":
    main()
