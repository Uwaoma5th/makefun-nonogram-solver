# Nonogram solver

A nonogram (paint-by-numbers) solver written for make.fun's "Build the best
nonogram solver, 2 December 2026" bounty.

## How it works

- **Exact line solving**: each row and column is solved by forward/backward
  reachability DP over its clue, forcing every cell that is the same in all
  consistent placements. A work queue re-solves only lines whose crossing
  cells changed.
- **Line probing**: the most constrained line (fewest consistent placements)
  is probed — every placement is tried on a scratch copy and propagated;
  placements that contradict are eliminated and cells common to the survivors
  are forced.
- **Backtracking search**: when probing stalls, the search branches on the
  most constrained line's placements (few placements) or on a single cell of
  that line, with deterministic ordering.
- **Deterministic**: no clock, no randomness, fixed work budgets tiered by
  puzzle size, so two runs write identical bytes.

## Run it

```sh
MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

Reads `/input/<id>/puzzle.txt` (or `$MAKEFUN_INPUT_DIR`) and writes
`/output/<id>/solution.txt` (`#` filled, `.` empty, one line per row).
