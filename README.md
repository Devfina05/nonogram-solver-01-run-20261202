# nonogram-solver-01-run-20261202

[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/Devfina05/nonogram-solver-01-run-20261202/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/Devfina05/nonogram-solver-01-run-20261202/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

A nonogram solver for the make.fun "Build the best nonogram solver" bounty. One program (`main.ts`, Node 22, standard library only) answers all 10 instances of a set in a single run, within the 60-second wall budget.

## How it works

Random planted grids leave exact line solving almost nothing to do — on the practice set, line solving to a fixpoint settles only a handful of cells — so the solver is built around search guided by belief propagation:

1. **Exact line solving.** For every row and column, a forward/backward dynamic program over the clue blocks computes the cells every consistent placement agrees on. Repeated to a fixpoint with dirty-line tracking, so a trial that sets one cell re-solves only the lines it touches.
2. **Belief propagation with separate row and column messages.** Each row's marginals are computed from the column messages alone, and each column's from the row messages alone, iterated to a fixed point, so no line ever feeds its own message back into itself. Marginals come from a weighted forward/backward DP over the clue blocks (log-free prefix products with zero counts, so a decided cell's zero weight stays exact).
3. **Agreement-ordered depth-first search.** A cell is only trusted when its row and column messages agree (both on the same side); the search branches on the unknown cell whose messages agree most strongly, agreed side first, with full propagation after every choice. Both values are tried, so the search stays complete within its work budget. One belief run guides many cheap decisions before it is refreshed.

All budgets are counted in line solves, never in wall-clock time, and there is no randomness, so two runs on the same input write the same bytes.

## Local results (practice set, 10 instances)

- **6 of 10 solved** (all four small/medium instances plus two of the larger ones), verified with an independent clue checker; **deterministic** across two runs.
- Whole-set runtime about **14 s** locally (budget 60 s), single-threaded.

## Run it

```sh
mkdir -p out
MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

It reads `/input/<id>/puzzle.txt` (or `MAKEFUN_INPUT_DIR`) and writes `/output/<id>/solution.txt` (or `MAKEFUN_OUTPUT_DIR`), one `#`/`.` grid per instance.

## License

MIT
