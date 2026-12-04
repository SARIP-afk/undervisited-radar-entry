# Undervisited Radar: Rank the Next Roblox Breakout

Reads one snapshot of Roblox games and writes the up-to-10 eligible
games (`visits < 25,000`) most likely to reach 100,000 visits within
the 30 days after the snapshot, likeliest first.

## Model

A logistic regression over 28 per-game features, fitted on the 12
public practice snapshots (leave-one-snapshot-out CV: mean DCG 0.572,
9/12 passing at bar 0.4):

- **Recent momentum** — mean daily visits over the last 3 and 7 days
  (log scale), least-squares growth slopes over the last 3, 7 and 14
  days, recent-vs-prior ratios, last-day share and spike ratios.
- **Staying power** — favorite rate and average session length, plus
  their interactions with recent volume.
- **Distance to breakout** — total visits and `log(100000 - visits)`.
- **Shape** — share of nonzero days, consistency of the last week,
  spread of log daily visits, days since release, days actually live,
  and a new-launch flag (live ≤ 3 days).
- **Week context** (same for the whole snapshot) — platform-wide drift
  of last-7 vs prior-7 daily visits, the median eligible game's
  growth ratio, and the share of eligible games growing >3×.

A **week gate** outputs an empty list when the drift and median-growth
signals point to a no-breakout week:
`z = (drift − 1.075)/0.03 + (mg − 1.02)/0.03`; if `z < 0`, `ranked = []`.

**Pick rule.** `E` = sum of breakout probabilities over eligible games.
With exactly one eligible game, pick it only if `p > 0.05`. Otherwise
`k = max(2, min(10, round(E)))` and take the top-k games by probability
(ties broken by id ascending). Never an ineligible, duplicate, or
more-than-10 pick.

## Running it

Pure Python 3.13 standard library (`json`, `math`, `os`, `sys`) —
nothing to install. Runs in well under 2 s on ~340 games.

```sh
# on a single snapshot file
python3 main.py examples/input/p08.in   # writes /output/p08.out

# the way the grader runs it (env vars honored)
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
```

Output is one JSON line, e.g. `{"ranked": ["g123", "g45"]}`.

## Files

- `main.py` — the program.
- `README.md` — this file.
- `LICENSE` — MIT.
- `.makefun/owner.json` — entry ownership claim.
