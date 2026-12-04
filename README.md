# Undervisited Radar: Rank the Next Roblox Breakout

[![u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/P0hyujs/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard)

[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/P0hyujs/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard)

A logistic scorer that ranks the next Roblox breakout from a snapshot of
undervisited games, built for the
[make.fun Undervisited Radar bounty](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4).

It reads one JSON snapshot (`{"snapshot_date", "games": [...]}`), keeps only
games with fewer than 25,000 total visits, and writes `{"ranked": [...]}` —
at most 10 game ids, most likely breakout first. The score blends recent
daily-visit growth (over each game's active window), engagement
(favorites per visit, session length), and freshness; games older than 60
days are heavily penalised, and flat weeks answer with an empty list.

Dev grade: **92/100 — 12/13 public cases pass** (grade-local, process driver).

## Run

```
node main.ts
# reads $MAKEFUN_INPUT_DIR/<id>.in, writes {"ranked": [...]} to $MAKEFUN_OUTPUT_DIR/<id>.out
```

## License

MIT — see [LICENSE](LICENSE).
