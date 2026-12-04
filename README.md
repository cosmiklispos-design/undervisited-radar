[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/cosmiklispos-design/undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/cosmiklispos-design/undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

# Undervisited Radar

A program that reads one snapshot of Roblox game records and ranks the new
titles under 25,000 visits most likely to pass 100,000 visits within the
30 days after the snapshot — the likeliest first, at most 10 picks.

## How it works

The snapshot is a week of simulated platform data. A game's breakout is
driven by its latent growth: steady day-over-day growth in daily visits,
backed by staying power (favorites share, session length), and youth (old
games never break out). One-day spikes that fade are noise, not signal.

`main.ts` scores every eligible game with a gradient-boosted-trees model
(200 depth-2 trees, `model.json`, fitted on the kit's 12 public practice
snapshots) over 20 features: growth shape (log-linear slopes of the
3-day-smoothed daily series, recent level vs. median, spike ratio),
favorites share, session length, days since release, and the gap to the
100,000-visit bar.

Two week-level decisions sit on top of the per-game scores:

- **Empty-list gate.** When the whole platform is flat (total visits of
  the last 7 days barely above the first 7), the week is one where
  nothing broke out — and only an empty list passes such a week.
- **Adaptive pick count.** The number of picks maximises the expected
  DCG score: each extra pick adds its breakout probability times its rank
  weight, but past the expected number of breakouts it also grows the
  denominator. Quiet weeks get 2–4 picks, viral weeks up to 10.

On the 12 public practice snapshots (leave-one-case-out) this scores
about 0.68 on average, passing 10 of 13 dev cases at their bars.

## Running it

```sh
node main.ts <snapshot.json> <answer.json>
```

With no arguments it reads the single `*.in` file in `/input` (or
`./input`) and writes `/output/<id>.out` (or `./output/<id>.out`); with
neither, it reads stdin and writes stdout. Offline, deterministic, no
dependencies, well inside the 2-second per-case cap.

## Files

- `main.ts` — the entrypoint (Node.js 22, TypeScript run as-is).
- `model.json` — fitted tree weights (data, not code).
- `README.md`, `LICENSE` (MIT).
