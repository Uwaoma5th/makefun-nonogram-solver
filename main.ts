// Nonogram solver — entry for make.fun "Build the best nonogram solver, 2 December 2026".
//
// Approach: exact line solving by forward/backward reachability DP over each row
// and column, driven by a work queue, plus line probing (test every placement of
// the most constrained line; placements that contradict are eliminated and cells
// common to the survivors are forced) and binary cell branching as a fallback.
// Fully deterministic: no clock, no randomness, fixed work budgets, so two runs
// write identical bytes.
//
// Input:  /input/<id>/puzzle.txt  ("W H", then H row clues, then W column clues;
//         an empty clue is "0").
// Output: /output/<id>/solution.txt ('#' filled, '.' empty, one line per row).
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = -1;
const EMPTY = 0;
const FILLED = 1;

// Deterministic work budgets, tiered by puzzle size. A "step" is one line
// solve or one probe propagation; the whole 10-puzzle set stays comfortably
// inside the 60 s wall. Small puzzles solve in a few hundred steps; the
// largest ones are out of reach of exact search, so their budget only bounds
// the time spent failing.
function stepsFor(p: Puzzle): number {
  const m = Math.max(p.width, p.height);
  if (m <= 30) return 10000;
  if (m <= 50) return 60000;
  return 20000;
}
const MAX_PLACEMENTS_PROBE = 16;

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.split('\n').map((l) => l.trim()).filter((l) => l.length > 0);
  const [width, height] = lines[0]!.split(/\s+/).map(Number);
  const clue = (s: string): number[] => (s === '0' ? [] : s.split(/\s+/).map(Number));
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let r = 0; r < height!; r++) rows.push(clue(lines[1 + r]!));
  for (let c = 0; c < width!; c++) cols.push(clue(lines[1 + height! + c]!));
  return { width: width!, height: height!, rows, cols };
}

// ---------------------------------------------------------------------------
// Line solving. `known` is the line's cells (UNKNOWN/EMPTY/FILLED), `blocks`
// its clue. Returns the forced values for every cell, or null if the line is
// contradictory. A cell is forced filled iff no consistent placement leaves it
// empty; forced empty iff no consistent placement fills it. Reachability is
// computed with a forward pass (can the first j blocks fit in the first i
// cells) and a backward pass (can blocks j.. fit in cells i..).
// ---------------------------------------------------------------------------
function solveLine(known: Int8Array, blocks: number[]): Int8Array | null {
  const n = known.length;
  const k = blocks.length;
  const fwd = new Uint8Array((n + 1) * (k + 1));
  const fwdAt = (i: number, j: number) => fwd[i * (k + 1) + j]!;
  const fwdSet = (i: number, j: number, v: number) => { fwd[i * (k + 1) + j] = v; };
  fwdSet(0, 0, 1);
  for (let i = 1; i <= n; i++) fwdSet(i, 0, fwdAt(i - 1, 0) && known[i - 1] !== FILLED ? 1 : 0);
  for (let j = 1; j <= k; j++) {
    const len = blocks[j - 1]!;
    for (let i = 1; i <= n; i++) {
      let ok = 0;
      if (known[i - 1] !== FILLED && fwdAt(i - 1, j)) ok = 1;
      else if (i >= len) {
        let clear = 1;
        for (let p = i - len; p < i; p++) if (known[p] === EMPTY) { clear = 0; break; }
        if (clear && (i - len === 0 || known[i - len - 1] !== FILLED)) {
          const prev = i - len === 0 ? 0 : i - len - 1;
          if (fwdAt(prev, j - 1)) ok = 1;
        }
      }
      fwdSet(i, j, ok);
    }
  }
  if (!fwdAt(n, k)) return null;
  const bwd = new Uint8Array((n + 1) * (k + 1));
  const bwdAt = (i: number, j: number) => bwd[i * (k + 1) + j]!;
  const bwdSet = (i: number, j: number, v: number) => { bwd[i * (k + 1) + j] = v; };
  bwdSet(n, k, 1);
  for (let i = n - 1; i >= 0; i--) bwdSet(i, k, bwdAt(i + 1, k) && known[i] !== FILLED ? 1 : 0);
  for (let j = k - 1; j >= 0; j--) {
    const len = blocks[j]!;
    for (let i = n - 1; i >= 0; i--) {
      let ok = 0;
      if (known[i] !== FILLED && bwdAt(i + 1, j)) ok = 1;
      else if (i + len <= n) {
        let clear = 1;
        for (let p = i; p < i + len; p++) if (known[p] === EMPTY) { clear = 0; break; }
        if (clear && (i + len === n || known[i + len] !== FILLED)) {
          const next = i + len === n ? n : i + len + 1;
          if (bwdAt(next, j + 1)) ok = 1;
        }
      }
      bwdSet(i, j, ok);
    }
  }
  const out = new Int8Array(n);
  for (let p = 0; p < n; p++) {
    let canFill = 0;
    if (known[p] !== EMPTY) {
      for (let j = 0; j < k && !canFill; j++) {
        const len = blocks[j]!;
        const sMin = Math.max(0, p - len + 1);
        const sMax = Math.min(p, n - len);
        for (let s = sMin; s <= sMax; s++) {
          let clear = 1;
          for (let q = s; q < s + len; q++) if (known[q] === EMPTY) { clear = 0; break; }
          if (!clear) continue;
          if (s > 0 && known[s - 1] === FILLED) continue;
          if (s + len < n && known[s + len] === FILLED) continue;
          const prev = s === 0 ? 0 : s - 1;
          const next = s + len === n ? n : s + len + 1;
          if (fwdAt(prev, j) && bwdAt(next, j + 1)) { canFill = 1; break; }
        }
      }
    }
    let canEmpty = 0;
    if (known[p] !== FILLED) {
      for (let j = 0; j <= k; j++) {
        if (fwdAt(p, j) && bwdAt(p + 1, j)) { canEmpty = 1; break; }
      }
    }
    if (!canFill && !canEmpty) return null;
    out[p] = canFill && !canEmpty ? FILLED : !canFill && canEmpty ? EMPTY : UNKNOWN;
  }
  return out;
}

// Count the consistent placements of a line, capped at `cap` (returns cap
// when there are at least that many). Counting DP over (position, block).
function countPlacements(known: Int8Array, blocks: number[], cap: number): number {
  const n = known.length;
  const k = blocks.length;
  // dp[i][j]: ways to place first j blocks in cells [0, i), capped at cap.
  const dp = new Float64Array((n + 1) * (k + 1));
  const at = (i: number, j: number) => dp[i * (k + 1) + j]!;
  const set = (i: number, j: number, v: number) => { dp[i * (k + 1) + j] = v >= cap ? cap : v; };
  set(0, 0, 1);
  for (let i = 1; i <= n; i++) set(i, 0, known[i - 1] !== FILLED ? at(i - 1, 0) : 0);
  for (let j = 1; j <= k; j++) {
    const len = blocks[j - 1]!;
    for (let i = 1; i <= n; i++) {
      let v = 0;
      if (known[i - 1] !== FILLED) v += at(i - 1, j);
      if (i >= len) {
        let clear = 1;
        for (let p = i - len; p < i; p++) if (known[p] === EMPTY) { clear = 0; break; }
        if (clear && (i - len === 0 || known[i - len - 1] !== FILLED)) {
          const prev = i - len === 0 ? 0 : i - len - 1;
          v += at(prev, j - 1);
        }
      }
      set(i, j, v);
    }
  }
  return at(n, k);
}

// Enumerate every placement of `blocks` on a line consistent with `known`.
// A placement is a Uint8Array of 0/1 over the line's cells. Stops after `cap`
// placements and reports whether it hit the cap.
function enumeratePlacements(
  known: Int8Array, blocks: number[], cap: number,
): { placements: Uint8Array[]; capped: boolean } {
  const n = known.length;
  const placements: Uint8Array[] = [];
  const cur = new Uint8Array(n);
  let capped = false;
  const rec = (bi: number, pos: number): void => {
    if (capped) return;
    if (bi === blocks.length) {
      for (let p = pos; p < n; p++) if (known[p] === FILLED) return;
      placements.push(cur.slice());
      if (placements.length >= cap) capped = true;
      return;
    }
    const len = blocks[bi]!;
    let rest = 0;
    for (let b = bi + 1; b < blocks.length; b++) rest += blocks[b]! + 1;
    for (let s = pos; s + len + rest <= n; s++) {
      let gapOk = 1;
      for (let p = pos; p < s; p++) if (known[p] === FILLED) { gapOk = 0; break; }
      if (!gapOk) break;
      let clear = 1;
      for (let p = s; p < s + len; p++) if (known[p] === EMPTY) { clear = 0; break; }
      if (!clear) continue;
      if (s + len < n && known[s + len] === FILLED) continue;
      for (let p = s; p < s + len; p++) cur[p] = 1;
      rec(bi + 1, s + len + 1);
      for (let p = s; p < s + len; p++) cur[p] = 0;
      if (capped) return;
    }
  };
  rec(0, 0);
  return { placements, capped };
}

class Solver {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
  grid: Int8Array;
  steps = 0;
  maxSteps: number;
  rowBuf: Int8Array;
  colBuf: Int8Array;
  rowDirty: Uint8Array;
  colDirty: Uint8Array;
  queue: number[]; // line ids: 0..H-1 rows, H..H+W-1 cols

  constructor(p: Puzzle, maxSteps: number) {
    this.width = p.width;
    this.height = p.height;
    this.rows = p.rows;
    this.cols = p.cols;
    this.grid = new Int8Array(p.width * p.height).fill(UNKNOWN);
    this.maxSteps = maxSteps;
    this.rowBuf = new Int8Array(p.width);
    this.colBuf = new Int8Array(p.height);
    this.rowDirty = new Uint8Array(p.height).fill(1);
    this.colDirty = new Uint8Array(p.width).fill(1);
    this.queue = [];
    for (let r = 0; r < p.height; r++) this.queue.push(r);
    for (let c = 0; c < p.width; c++) this.queue.push(p.height + c);
  }

  idx(r: number, c: number) { return r * this.width + c; }

  clone(): Solver {
    const s = Object.create(Solver.prototype) as Solver;
    s.width = this.width; s.height = this.height;
    s.rows = this.rows; s.cols = this.cols;
    s.grid = this.grid.slice();
    s.steps = this.steps; s.maxSteps = this.maxSteps;
    s.rowBuf = new Int8Array(this.width);
    s.colBuf = new Int8Array(this.height);
    s.rowDirty = new Uint8Array(this.height).fill(1);
    s.colDirty = new Uint8Array(this.width).fill(1);
    s.queue = [];
    for (let r = 0; r < this.height; r++) s.queue.push(r);
    for (let c = 0; c < this.width; c++) s.queue.push(this.height + c);
    return s;
  }

  unknowns(): number {
    let u = 0;
    for (let i = 0; i < this.grid.length; i++) if (this.grid[i] === UNKNOWN) u++;
    return u;
  }

  // Solve one line and apply forced cells; marks crossing lines dirty.
  // Returns false on contradiction.
  private applyLine(isRow: boolean, index: number): boolean {
    this.steps++;
    let solved: Int8Array | null;
    if (isRow) {
      for (let c = 0; c < this.width; c++) this.rowBuf[c] = this.grid[this.idx(index, c)]!;
      solved = solveLine(this.rowBuf, this.rows[index]!);
      if (solved === null) return false;
      for (let c = 0; c < this.width; c++) {
        const v = solved[c]!;
        if (v !== UNKNOWN && this.grid[this.idx(index, c)] === UNKNOWN) {
          this.grid[this.idx(index, c)] = v;
          if (!this.colDirty[c]) { this.colDirty[c] = 1; this.queue.push(this.height + c); }
        }
      }
    } else {
      for (let r = 0; r < this.height; r++) this.colBuf[r] = this.grid[this.idx(r, index)]!;
      solved = solveLine(this.colBuf, this.cols[index]!);
      if (solved === null) return false;
      for (let r = 0; r < this.height; r++) {
        const v = solved[r]!;
        if (v !== UNKNOWN && this.grid[this.idx(r, index)] === UNKNOWN) {
          this.grid[this.idx(r, index)] = v;
          if (!this.rowDirty[r]) { this.rowDirty[r] = 1; this.queue.push(r); }
        }
      }
    }
    return true;
  }

  // Propagate to a fixed point using the work queue.
  propagate(): 'solved' | 'stuck' | 'contradiction' {
    while (this.queue.length > 0) {
      if (this.steps >= this.maxSteps) return 'stuck';
      const id = this.queue.pop()!;
      if (id < this.height) {
        if (!this.rowDirty[id]) continue;
        this.rowDirty[id] = 0;
        if (!this.applyLine(true, id)) return 'contradiction';
      } else {
        const c = id - this.height;
        if (!this.colDirty[c]) continue;
        this.colDirty[c] = 0;
        if (!this.applyLine(false, c)) return 'contradiction';
      }
    }
    return this.unknowns() === 0 ? 'solved' : 'stuck';
  }

  // The unknown line with the fewest consistent placements (>1, and at most
  // MAX_PLACEMENTS_PROBE so probing it stays cheap). Returns null if every
  // unknown line has 0/1 placements or more than the probe cap.
  pickProbeLine(): { isRow: boolean; index: number; count: number } | null {
    let best: { isRow: boolean; index: number; count: number } | null = null;
    for (let r = 0; r < this.height; r++) {
      let hasUnknown = 0;
      for (let c = 0; c < this.width; c++) {
        this.rowBuf[c] = this.grid[this.idx(r, c)]!;
        if (this.grid[this.idx(r, c)] === UNKNOWN) hasUnknown = 1;
      }
      if (!hasUnknown) continue;
      const n = countPlacements(this.rowBuf, this.rows[r]!, MAX_PLACEMENTS_PROBE + 1);
      if (n <= 1 || n > MAX_PLACEMENTS_PROBE) continue;
      if (best === null || n < best.count) {
        best = { isRow: true, index: r, count: n };
        if (n === 2) return best;
      }
    }
    for (let c = 0; c < this.width; c++) {
      let hasUnknown = 0;
      for (let r = 0; r < this.height; r++) {
        this.colBuf[r] = this.grid[this.idx(r, c)]!;
        if (this.grid[this.idx(r, c)] === UNKNOWN) hasUnknown = 1;
      }
      if (!hasUnknown) continue;
      const n = countPlacements(this.colBuf, this.cols[c]!, MAX_PLACEMENTS_PROBE + 1);
      if (n <= 1 || n > MAX_PLACEMENTS_PROBE) continue;
      if (best === null || n < best.count) {
        best = { isRow: false, index: c, count: n };
        if (n === 2) return best;
      }
    }
    return best;
  }

  // Probe one line: try every placement on a scratch copy and propagate.
  // Survivors are placements that do not contradict. Cells identical across
  // all survivors are forced in this grid. Returns 'forced' if anything was
  // forced or a single placement was applied, 'none' if nothing was learned,
  // 'contradiction' if no placement survives.
  probeLine(isRow: boolean, index: number): 'forced' | 'none' | 'contradiction' {
    let known: Int8Array;
    let blocks: number[];
    let len: number;
    if (isRow) {
      len = this.width;
      known = this.rowBuf;
      blocks = this.rows[index]!;
      for (let c = 0; c < this.width; c++) known[c] = this.grid[this.idx(index, c)]!;
    } else {
      len = this.height;
      known = this.colBuf;
      blocks = this.cols[index]!;
      for (let r = 0; r < this.height; r++) known[r] = this.grid[this.idx(r, index)]!;
    }
    const { placements, capped } = enumeratePlacements(known, blocks, MAX_PLACEMENTS_PROBE);
    if (capped || placements.length <= 1) return 'none';
    const survivors: Uint8Array[] = [];
    for (const pl of placements) {
      if (this.steps >= this.maxSteps) return 'none';
      const trial = this.clone();
      trial.steps = this.steps;
      if (isRow) {
        for (let c = 0; c < this.width; c++) trial.grid[trial.idx(index, c)] = pl[c] ? FILLED : EMPTY;
      } else {
        for (let r = 0; r < this.height; r++) trial.grid[trial.idx(r, index)] = pl[r] ? FILLED : EMPTY;
      }
      const st = trial.propagate();
      this.steps = trial.steps;
      if (st !== 'contradiction') survivors.push(pl);
    }
    if (survivors.length === 0) return 'contradiction';
    if (survivors.length === 1) {
      const pl = survivors[0]!;
      let changed = 0;
      if (isRow) {
        for (let c = 0; c < this.width; c++) {
          if (this.grid[this.idx(index, c)] === UNKNOWN) {
            this.grid[this.idx(index, c)] = pl[c] ? FILLED : EMPTY;
            changed = 1;
            if (!this.colDirty[c]) { this.colDirty[c] = 1; this.queue.push(this.height + c); }
          }
        }
      } else {
        for (let r = 0; r < this.height; r++) {
          if (this.grid[this.idx(r, index)] === UNKNOWN) {
            this.grid[this.idx(r, index)] = pl[r] ? FILLED : EMPTY;
            changed = 1;
            if (!this.rowDirty[r]) { this.rowDirty[r] = 1; this.queue.push(r); }
          }
        }
      }
      return changed ? 'forced' : 'none';
    }
    // Force cells identical across all survivors.
    let changed = 0;
    for (let p = 0; p < len; p++) {
      let allFill = 1;
      let allEmpty = 1;
      for (const pl of survivors) {
        if (pl[p]) allEmpty = 0; else allFill = 0;
      }
      if (!allFill && !allEmpty) continue;
      const v = allFill ? FILLED : EMPTY;
      if (isRow) {
        if (this.grid[this.idx(index, p)] === UNKNOWN) {
          this.grid[this.idx(index, p)] = v;
          changed = 1;
          if (!this.colDirty[p]) { this.colDirty[p] = 1; this.queue.push(this.height + p); }
        }
      } else {
        if (this.grid[this.idx(p, index)] === UNKNOWN) {
          this.grid[this.idx(p, index)] = v;
          changed = 1;
          if (!this.rowDirty[p]) { this.rowDirty[p] = 1; this.queue.push(p); }
        }
      }
    }
    return changed ? 'forced' : 'none';
  }

  // First unknown cell of the line with the fewest consistent placements
  // (count capped at 65), or the first unknown cell overall.
  pickBranchCell(): number {
    let bestIsRow = true;
    let bestIndex = -1;
    let bestCount = 66;
    for (let r = 0; r < this.height; r++) {
      let hasUnknown = 0;
      for (let c = 0; c < this.width; c++) {
        this.rowBuf[c] = this.grid[this.idx(r, c)]!;
        if (this.grid[this.idx(r, c)] === UNKNOWN) hasUnknown = 1;
      }
      if (!hasUnknown) continue;
      const n = countPlacements(this.rowBuf, this.rows[r]!, 65);
      if (n < bestCount) { bestCount = n; bestIsRow = true; bestIndex = r; }
    }
    for (let c = 0; c < this.width; c++) {
      let hasUnknown = 0;
      for (let r = 0; r < this.height; r++) {
        this.colBuf[r] = this.grid[this.idx(r, c)]!;
        if (this.grid[this.idx(r, c)] === UNKNOWN) hasUnknown = 1;
      }
      if (!hasUnknown) continue;
      const n = countPlacements(this.colBuf, this.cols[c]!, 65);
      if (n < bestCount) { bestCount = n; bestIsRow = false; bestIndex = c; }
    }
    if (bestIndex !== -1) {
      if (bestIsRow) {
        for (let c = 0; c < this.width; c++) {
          if (this.grid[this.idx(bestIndex, c)] === UNKNOWN) return this.idx(bestIndex, c);
        }
      } else {
        for (let r = 0; r < this.height; r++) {
          if (this.grid[this.idx(r, bestIndex)] === UNKNOWN) return this.idx(r, bestIndex);
        }
      }
    }
    for (let i = 0; i < this.grid.length; i++) {
      if (this.grid[i] === UNKNOWN) return i;
    }
    return -1;
  }

  search(): boolean {
    for (;;) {
      if (this.steps >= this.maxSteps) return false;
      const st = this.propagate();
      if (st === 'solved') return true;
      if (st === 'contradiction') return false;
      // Probe the most constrained line; repeat while it keeps forcing.
      let progressed = false;
      for (;;) {
        const line = this.pickProbeLine();
        if (line === null) break;
        const res = this.probeLine(line.isRow, line.index);
        if (res === 'contradiction') return false;
        if (res === 'none') break;
        progressed = true;
        const st2 = this.propagate();
        if (st2 === 'solved') return true;
        if (st2 === 'contradiction') return false;
        if (this.steps >= this.maxSteps) return false;
      }
      void progressed;
      // No probeable line or probing stalled: branch. If the most
      // constrained line has few placements, branch on its placements (each
      // fixes a whole line); otherwise branch on a single cell of it.
      const line = this.pickProbeLine();
      if (line !== null && line.count <= 8) {
        let known: Int8Array;
        let blocks: number[];
        if (line.isRow) {
          known = this.rowBuf;
          blocks = this.rows[line.index]!;
          for (let c = 0; c < this.width; c++) known[c] = this.grid[this.idx(line.index, c)]!;
        } else {
          known = this.colBuf;
          blocks = this.cols[line.index]!;
          for (let r = 0; r < this.height; r++) known[r] = this.grid[this.idx(r, line.index)]!;
        }
        const { placements } = enumeratePlacements(known, blocks, MAX_PLACEMENTS_PROBE);
        if (placements.length > 1) {
          const saved = this.grid.slice();
          for (const pl of placements) {
            if (this.steps >= this.maxSteps) { this.grid = saved; return false; }
            this.grid = saved.slice();
            if (line.isRow) {
              for (let c = 0; c < this.width; c++) this.grid[this.idx(line.index, c)] = pl[c] ? FILLED : EMPTY;
            } else {
              for (let r = 0; r < this.height; r++) this.grid[this.idx(r, line.index)] = pl[r] ? FILLED : EMPTY;
            }
            this.rowDirty.fill(1);
            this.colDirty.fill(1);
            this.queue = [];
            for (let r = 0; r < this.height; r++) this.queue.push(r);
            for (let c = 0; c < this.width; c++) this.queue.push(this.height + c);
            if (this.search()) return true;
          }
          this.grid = saved;
          return false;
        }
      }
      const cell = this.pickBranchCell();
      if (cell === -1) return true;
      const saved = this.grid.slice();
      for (const v of [FILLED, EMPTY]) {
        if (this.steps >= this.maxSteps) { this.grid = saved; return false; }
        this.grid = saved.slice();
        this.grid[cell] = v;
        this.rowDirty.fill(1);
        this.colDirty.fill(1);
        this.queue = [];
        for (let r = 0; r < this.height; r++) this.queue.push(r);
        for (let c = 0; c < this.width; c++) this.queue.push(this.height + c);
        if (this.search()) return true;
      }
      this.grid = saved;
      return false;
    }
  }

  solve(): boolean {
    return this.search();
  }

  render(): string {
    const lines: string[] = [];
    for (let r = 0; r < this.height; r++) {
      let line = '';
      for (let c = 0; c < this.width; c++) line += this.grid[this.idx(r, c)] === FILLED ? '#' : '.';
      lines.push(line);
    }
    return lines.join('\n') + '\n';
  }
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const solver = new Solver(puzzle, stepsFor(puzzle));
  solver.solve();
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), solver.render());
}
