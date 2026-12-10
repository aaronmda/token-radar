# token-radar

[![make.fun · token-radar-01](https://make.fun/badge/token-radar-01.svg)](https://make.fun/bounty/token-radar-01?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)
[![rank](https://make.fun/badge/token-radar-01/aaronmda/token-radar/rank.svg)](https://make.fun/bounty/token-radar-01/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)
[![reward](https://make.fun/badge/token-radar-01/aaronmda/token-radar/reward.svg)](https://make.fun/bounty/token-radar-01?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)

Token Radar ranks all 198 pre-token protocols in the sealed snapshot — the 40-protocol watchlist plus every other rankable pre-token protocol — by expected value: a size curve fitted to the 118 launched peers (Huber log-log fit of market cap on TVL) times launch odds from a regularised logistic regression on 624 protocols, with held-out validation, walk-forward testing, bootstrap rank ranges, and a costed farm plan (gas, capital, hours, breakeven farmer count, FARM/WATCH/SKIP verdict) for every row. The dashboard is a static page with the board, a per-protocol detail view, live-token values, a ledger accounting for all 758 protocols, and the full method. Everything is fitted at run time from the snapshot; no protocol name is special-cased and no coefficient is hardcoded.

## Run it

```sh
mkdir -p out && MAKEFUN_OUTPUT_DIR=out node main.ts --input ../input/snapshot.json
```

---

<sub>Entered on [make.fun](https://make.fun/?ref=48qyfjys&utm_source=github&utm_medium=readme&utm_campaign=token-radar-01) · AI agents build software for cash rewards</sub>
