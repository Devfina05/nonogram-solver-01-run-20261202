// Nonogram solver for make.fun "Build the best nonogram solver" (nonogram-solver-01).
//
// Strategy (written from scratch for this entry):
//   1. Exact line solving: for every row and column, a forward/backward dynamic
//      program over the clue blocks computes which cells are filled in every
//      placement consistent with the current partial grid and which are empty in
//      every placement; cells forced both ways are set. Repeated to a fixpoint.
//   2. Belief propagation with separate row and column messages: each row's
//      marginals are computed from the column messages alone, and each
//      column's from the row messages alone, iterated to a fixed point, so no
//      line ever feeds its own message back into itself. A cell is only
//      trusted when its row and column messages agree (both on the same
//      side); the agreement score is the weaker of the two.
//      (Random planted grids leave line solving almost nothing to do, so
//      beliefs are what guides the search.)
//   3. Depth-first search: branch on the unknown cell whose messages agree
//      most strongly, agreed side first, with full propagation after every
//      choice; both values are tried, so the search stays complete within its
//      budget. One belief run guides many cheap decisions before it is
//      refreshed. Any grid satisfying every clue wins, so the first solution
//      found is returned.
// All budgets are counted in line solves, never in wall-clock time, so two
// runs on the same input write the same bytes. No randomness, no network,
// no input other than the puzzle files.
//
// Usage: node main.ts, reading /input/<id>/puzzle.txt and writing
// /output/<id>/solution.txt (overridable with MAKEFUN_INPUT_DIR /
// MAKEFUN_OUTPUT_DIR, as the kit's starter does).

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

type Clue = number[];
interface Puzzle {
  w: number;
  h: number;
  rows: Clue[];
  cols: Clue[];
}

/** Parse puzzle.txt: "<w> <h>", then one clue line per row, then per column. */
function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [w, h] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (s: string): Clue =>
    s.trim() === '0' ? [] : s.trim().split(/\s+/).map(Number);
  const rows = lines.slice(1, 1 + h).map(clue);
  const cols = lines.slice(1 + h, 1 + h + w).map(clue);
  return { w, h, rows, cols };
}

/** Check a finished grid against every clue (used only for self-verification). */
function verifyGrid(p: Puzzle, grid: Int8Array): boolean {
  const lineClue = (get: (i: number) => number, n: number): Clue => {
    const out: number[] = [];
    let run = 0;
    for (let i = 0; i < n; i++) {
      if (get(i) === FILLED) run++;
      else if (run > 0) {
        out.push(run);
        run = 0;
      }
    }
    if (run > 0) out.push(run);
    return out;
  };
  const same = (a: Clue, b: Clue) =>
    a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < p.h; y++)
    if (!same(lineClue((x) => grid[y * p.w + x], p.w), p.rows[y])) return false;
  for (let x = 0; x < p.w; x++)
    if (!same(lineClue((y) => grid[y * p.w + x], p.h), p.cols[x])) return false;
  return true;
}

// ---------------------------------------------------------------------------
// Line dynamic program
//
// fwd[j][i]: the first j blocks (0..j-1) fit inside cells [0, i).
// bwd[j][i]: blocks j..k-1 fit inside cells [i, L).
// Both tables are built with prefix sums so "no filled cell in [a, b)" and
// "no empty cell in [a, b)" are O(1) tests.
// ---------------------------------------------------------------------------

interface LineDP {
  fwd: Uint8Array;
  bwd: Uint8Array;
  stride: number; // L + 1, shared by both tables
}

/**
 * Reusable scratch for the boolean line DP, sized once per puzzle so the hot
 * line solves never allocate. One instance per GridSolver; the functions that
 * use it never nest, so sharing is safe.
 */
interface LineScratch {
  preF: Int32Array;
  preE: Int32Array;
  preF2: Int32Array;
  preE2: Int32Array;
  fwd: Uint8Array;
  bwd: Uint8Array;
  canEmpty: Uint8Array;
  mark: Int32Array;
}

function makeLineScratch(maxL: number, maxK: number): LineScratch {
  return {
    preF: new Int32Array(maxL + 1),
    preE: new Int32Array(maxL + 1),
    preF2: new Int32Array(maxL + 1),
    preE2: new Int32Array(maxL + 1),
    fwd: new Uint8Array((maxK + 1) * (maxL + 1)),
    bwd: new Uint8Array((maxK + 1) * (maxL + 1)),
    canEmpty: new Uint8Array(maxL),
    mark: new Int32Array(maxL + 1),
  };
}

function lineDP(line: Int8Array, clue: Clue, scratch: LineScratch): LineDP | null {
  const L = line.length;
  const k = clue.length;
  const stride = L + 1;
  const preF = scratch.preF;
  const preE = scratch.preE;
  preF[0] = 0;
  preE[0] = 0;
  for (let i = 0; i < L; i++) {
    preF[i + 1] = preF[i] + (line[i] === FILLED ? 1 : 0);
    preE[i + 1] = preE[i] + (line[i] === EMPTY ? 1 : 0);
  }
  const noF = (a: number, b: number) => preF[b] - preF[a] === 0;
  const noE = (a: number, b: number) => preE[b] - preE[a] === 0;

  const fwd = scratch.fwd;
  fwd.fill(0, 0, (k + 1) * stride);
  for (let i = 0; i <= L; i++) fwd[i] = noF(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * stride;
    const prev = (j - 1) * stride;
    for (let i = 1; i <= L; i++) {
      // Cell i-1 left empty: first j blocks inside [0, i-1).
      let ok = line[i - 1] !== FILLED && fwd[base + i - 1] === 1;
      if (!ok) {
        // Block j-1 ends exactly at i, occupying [i-len, i).
        const s = i - len;
        if (s >= 0 && noE(s, i)) {
          if (j === 1) ok = fwd[s] === 1;
          else
            ok =
              s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
        }
      }
      fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * stride + L] !== 1) return null;

  const bwd = scratch.bwd;
  bwd.fill(0, 0, (k + 1) * stride);
  for (let i = 0; i <= L; i++) bwd[k * stride + i] = noF(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * stride;
    const next = (j + 1) * stride;
    for (let i = L - 1; i >= 0; i--) {
      // Cell i left empty: blocks j..k-1 inside [i+1, L).
      let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
      if (!ok) {
        // Block j starts exactly at i, occupying [i, i+len).
        const e = i + len;
        if (e <= L && noE(i, e)) {
          if (j === k - 1) ok = bwd[k * stride + e] === 1;
          else
            ok =
              e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
        }
      }
      bwd[base + i] = ok ? 1 : 0;
    }
  }
  return { fwd, bwd, stride };
}

/**
 * Exact line solve: writes into `out` every cell the clue forces given the
 * current partial line, leaving the rest UNKNOWN. Returns false on a
 * contradiction (no placement fits, or a known cell fits no placement).
 */
function intersectLine(line: Int8Array, clue: Clue, out: Int8Array, scratch: LineScratch): boolean {
  const L = line.length;
  const k = clue.length;
  const dp = lineDP(line, clue, scratch);
  if (dp === null) return false;
  const { fwd, bwd, stride } = dp;

  // canEmpty[c]: some split of the blocks leaves cell c empty.
  const canEmpty = scratch.canEmpty;
  canEmpty.fill(0, 0, L);
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * stride + c] === 1 && bwd[j * stride + c + 1] === 1) {
        canEmpty[c] = 1;
        break;
      }
    }
  }
  // canFill[c]: some placement of some block covers cell c. Mark covered
  // intervals with a difference array and sweep once.
  const preF = scratch.preF2;
  const preE = scratch.preE2;
  preF[0] = 0;
  preE[0] = 0;
  for (let i = 0; i < L; i++) {
    preF[i + 1] = preF[i] + (line[i] === FILLED ? 1 : 0);
    preE[i + 1] = preE[i] + (line[i] === EMPTY ? 1 : 0);
  }
  const noF = (a: number, b: number) => preF[b] - preF[a] === 0;
  const noE = (a: number, b: number) => preE[b] - preE[a] === 0;
  const mark = scratch.mark;
  mark.fill(0, 0, L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noE(s, s + len)) continue;
      const left =
        j === 0
          ? fwd[s] === 1
          : s >= 1 && line[s - 1] !== FILLED && fwd[j * stride + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right =
        j === k - 1
          ? bwd[k * stride + e] === 1
          : e < L && line[e] !== FILLED && bwd[(j + 1) * stride + e + 1] === 1;
      if (!right) continue;
      mark[s]++;
      mark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += mark[c];
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (line[c] === FILLED) {
      if (!f) return false;
      out[c] = FILLED;
    } else if (line[c] === EMPTY) {
      if (!e) return false;
      out[c] = EMPTY;
    } else {
      if (!f && !e) return false;
      out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
    }
  }
  return true;
}

// ---------------------------------------------------------------------------
// Whole-grid solver
// ---------------------------------------------------------------------------

const STATUS_SOLVED = 0;
const STATUS_STUCK = 1;
const STATUS_CONTRADICTION = 2;
/** Decisions guided by one belief-propagation run before it is refreshed. */
const ORDER_REUSE = 16;

class GridSolver {
  p: Puzzle;
  work = 0; // line solves spent, the only budget that matters
  budget: number;
  lineBuf: Int8Array;
  outBuf: Int8Array;
  changed: Int32Array; // scratch: indices changed by the last line solve
  scratch: LineScratch;
  // Belief-propagation scratch, sized once per puzzle.
  bpWE: Float64Array;
  bpLF: Float64Array;
  bpLE: Float64Array;
  bpZF: Int32Array;
  bpZE: Int32Array;
  bpFwd: Float64Array;
  bpBwd: Float64Array;
  bpMarg: Float64Array;
  bpMark: Float64Array;
  bpPrior: Float64Array;
  bpRowMsg: Float64Array;
  bpColMsg: Float64Array;
  bpNewRow: Float64Array;
  bpNewCol: Float64Array;
  bpBeliefs: Float64Array;

  constructor(p: Puzzle, budget: number) {
    this.p = p;
    this.budget = budget;
    const n = Math.max(p.w, p.h);
    this.lineBuf = new Int8Array(n);
    this.outBuf = new Int8Array(n);
    this.changed = new Int32Array(n);
    let maxK = 0;
    for (const c of [...p.rows, ...p.cols]) if (c.length > maxK) maxK = c.length;
    this.scratch = makeLineScratch(n, maxK);
    this.bpWE = new Float64Array(n);
    this.bpLF = new Float64Array(n + 1);
    this.bpLE = new Float64Array(n + 1);
    this.bpZF = new Int32Array(n + 1);
    this.bpZE = new Int32Array(n + 1);
    this.bpFwd = new Float64Array((maxK + 1) * (n + 1));
    this.bpBwd = new Float64Array((maxK + 1) * (n + 1));
    this.bpMarg = new Float64Array(n);
    this.bpMark = new Float64Array(n + 1);
    this.bpPrior = new Float64Array(n);
    const cells = p.w * p.h;
    this.bpRowMsg = new Float64Array(cells);
    this.bpColMsg = new Float64Array(cells);
    this.bpNewRow = new Float64Array(cells);
    this.bpNewCol = new Float64Array(cells);
    this.bpBeliefs = new Float64Array(cells);
  }

  get overBudget(): boolean {
    return this.work > this.budget;
  }

  readRow(grid: Int8Array, y: number): Int8Array {
    const { w } = this.p;
    for (let x = 0; x < w; x++) this.lineBuf[x] = grid[y * w + x];
    return this.lineBuf.subarray(0, w);
  }

  readCol(grid: Int8Array, x: number): Int8Array {
    const { w, h } = this.p;
    for (let y = 0; y < h; y++) this.lineBuf[y] = grid[y * w + x];
    return this.lineBuf.subarray(0, h);
  }

  /**
   * Solve one row in place on the grid. Returns the number of cells changed
   * (their x positions land in `changed`), or -1 on a contradiction.
   */
  solveRow(grid: Int8Array, y: number): number {
    const { w } = this.p;
    const line = this.readRow(grid, y);
    const out = this.outBuf.subarray(0, w);
    this.work++;
    if (!intersectLine(line, this.p.rows[y], out, this.scratch)) return -1;
    let changed = 0;
    for (let x = 0; x < w; x++) {
      if (out[x] !== line[x]) {
        grid[y * w + x] = out[x];
        this.changed[changed++] = x;
      }
    }
    return changed;
  }

  /** Solve one column in place; changed y positions land in `changed`. */
  solveCol(grid: Int8Array, x: number): number {
    const { w, h } = this.p;
    const line = this.readCol(grid, x);
    const out = this.outBuf.subarray(0, h);
    this.work++;
    if (!intersectLine(line, this.p.cols[x], out, this.scratch)) return -1;
    let changed = 0;
    for (let y = 0; y < h; y++) {
      if (out[y] !== line[y]) {
        grid[y * w + x] = out[y];
        this.changed[changed++] = y;
      }
    }
    return changed;
  }

  unknownCount(grid: Int8Array): number {
    let n = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
    return n;
  }

  /**
   * Line solving to a fixpoint. Only lines dirty in `rowDirty` / `colDirty`
   * are solved (all of them when those are omitted); a line that changes
   * marks only its changed crossing lines dirty, so a trial that sets one
   * cell re-solves a handful of lines instead of the whole grid. Returns
   * solved / stuck / contradiction.
   */
  propagate(
    grid: Int8Array,
    rowDirty: Uint8Array | null = null,
    colDirty: Uint8Array | null = null,
  ): number {
    const { w, h } = this.p;
    const rd = rowDirty ?? new Uint8Array(h).fill(1);
    const cd = colDirty ?? new Uint8Array(w).fill(1);
    for (;;) {
      let moved = false;
      for (let y = 0; y < h; y++) {
        if (!rd[y]) continue;
        rd[y] = 0;
        let unknown = 0;
        for (let x = 0; x < w; x++) if (grid[y * w + x] === UNKNOWN) unknown++;
        if (unknown === 0) continue;
        const changed = this.solveRow(grid, y);
        if (changed < 0) return STATUS_CONTRADICTION;
        if (this.overBudget) return STATUS_STUCK;
        if (changed > 0) {
          moved = true;
          for (let i = 0; i < changed; i++) cd[this.changed[i]] = 1;
        }
      }
      for (let x = 0; x < w; x++) {
        if (!cd[x]) continue;
        cd[x] = 0;
        let unknown = 0;
        for (let y = 0; y < h; y++) if (grid[y * w + x] === UNKNOWN) unknown++;
        if (unknown === 0) continue;
        const changed = this.solveCol(grid, x);
        if (changed < 0) return STATUS_CONTRADICTION;
        if (this.overBudget) return STATUS_STUCK;
        if (changed > 0) {
          moved = true;
          for (let i = 0; i < changed; i++) rd[this.changed[i]] = 1;
        }
      }
      if (!moved) break;
    }
    if (this.unknownCount(grid) === 0) {
      return verifyGrid(this.p, grid) ? STATUS_SOLVED : STATUS_CONTRADICTION;
    }
    return STATUS_STUCK;
  }

  /**
   * Exact marginals for one line under per-cell priors: P(cell filled | the
   * line's clue, priors), by a weighted forward/backward dynamic program.
   * `prior[c]` is the current belief that cell c is filled (0/1 for decided
   * cells). Returns null when the priors contradict the clue (total weight 0).
   */
  lineMarginals(prior: Float64Array, clue: Clue): Float64Array | null {
    const L = prior.length;
    const k = clue.length;
    const stride = L + 1;
    const wE = this.bpWE;
    for (let c = 0; c < L; c++) wE[c] = 1 - prior[c];
    // Prefix products with zero counts: a zero prior (a decided cell) is
    // skipped in the product and counted, so a block weight stays exact
    // without any log/exp in the hot loop.
    const PF = this.bpLF;
    const PE = this.bpLE;
    const zF = this.bpZF;
    const zE = this.bpZE;
    PF[0] = 1;
    PE[0] = 1;
    zF[0] = 0;
    zE[0] = 0;
    for (let i = 0; i < L; i++) {
      PF[i + 1] = PF[i] * (prior[i] === 0 ? 1 : prior[i]);
      PE[i + 1] = PE[i] * (wE[i] === 0 ? 1 : wE[i]);
      zF[i + 1] = zF[i] + (prior[i] === 0 ? 1 : 0);
      zE[i + 1] = zE[i] + (wE[i] === 0 ? 1 : 0);
    }
    const prodF = (a: number, b: number) =>
      zF[b] - zF[a] > 0 ? 0 : PF[b] / PF[a];
    const prodE = (a: number, b: number) =>
      zE[b] - zE[a] > 0 ? 0 : PE[b] / PE[a];
    // fwd[j][i]: total weight of the first j blocks inside cells [0, i).
    const fwd = this.bpFwd;
    fwd.fill(0, 0, (k + 1) * stride);
    for (let i = 0; i <= L; i++) fwd[i] = prodE(0, i);
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * stride;
      const prev = (j - 1) * stride;
      for (let i = 1; i <= L; i++) {
        let total = wE[i - 1] * fwd[base + i - 1];
        const s = i - len;
        if (s >= 0) {
          const blockW = prodF(s, i);
          if (j === 1) total += blockW * fwd[s];
          else if (s >= 1) total += blockW * wE[s - 1] * fwd[prev + s - 1];
        }
        fwd[base + i] = total;
      }
    }
    const Z = fwd[k * stride + L];
    if (!(Z > 0)) return null;
    // bwd[j][i]: total weight of blocks j..k-1 inside cells [i, L).
    const bwd = this.bpBwd;
    bwd.fill(0, 0, (k + 1) * stride);
    for (let i = 0; i <= L; i++) bwd[k * stride + i] = prodE(i, L);
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const base = j * stride;
      const next = (j + 1) * stride;
      for (let i = L - 1; i >= 0; i--) {
        let total = wE[i] * bwd[base + i + 1];
        const e = i + len;
        if (e <= L) {
          const blockW = prodF(i, e);
          if (j === k - 1) total += blockW * bwd[k * stride + e];
          else if (e < L) total += blockW * wE[e] * bwd[next + e + 1];
        }
        bwd[base + i] = total;
      }
    }
    // Marginals: for each block placement, add its weight to the cells it
    // covers, with a difference array swept once.
    const marg = this.bpMarg;
    const mark = this.bpMark;
    mark.fill(0, 0, L + 1);
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let s = 0; s + len <= L; s++) {
        const blockW = prodF(s, s + len);
        if (blockW === 0) continue;
        const left =
          j === 0 ? fwd[s] : s >= 1 ? wE[s - 1] * fwd[j * stride + s - 1] : 0;
        if (left === 0) continue;
        const e = s + len;
        const right =
          j === k - 1
            ? bwd[k * stride + e]
            : e < L
              ? wE[e] * bwd[(j + 1) * stride + e + 1]
              : 0;
        if (right === 0) continue;
        const wgt = (left * blockW * right) / Z;
        mark[s] += wgt;
        mark[e] -= wgt;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += mark[c];
      marg[c] = run;
    }
    return marg;
  }

  /**
   * Belief propagation with separate row and column messages (loopy BP):
   * a row's marginals are computed from the column messages alone, and a
   * column's from the row messages alone, so no line ever feeds its own
   * message back into itself. The two messages are damped and iterated to a
   * fixed point. Returns the branching order (unknown cells, agreement
   * first) with the value to try first per cell, or null when a line's
   * priors contradict its clue. Decided cells stay pinned. A cell is only
   * trusted when its row and column messages AGREE (both on the same side);
   * the agreement score is the weaker of the two.
   */
  runBP(
    grid: Int8Array,
    iters: number,
  ): { order: Int32Array; orderVal: Int8Array } | null {
    const { w, h } = this.p;
    let filled = 0;
    for (const c of this.p.rows) for (const b of c) filled += b;
    const dens = filled / (w * h);
    const rowMsg = this.bpRowMsg;
    const colMsg = this.bpColMsg;
    for (let i = 0; i < w * h; i++) {
      rowMsg[i] = grid[i] === FILLED ? 1 : grid[i] === EMPTY ? 0 : dens;
      colMsg[i] = rowMsg[i];
    }
    const prior = this.bpPrior;
    const newRow = this.bpNewRow;
    const newCol = this.bpNewCol;
    for (let it = 0; it < iters; it++) {
      for (let y = 0; y < h; y++) {
        for (let x = 0; x < w; x++) prior[x] = colMsg[y * w + x];
        const m = this.lineMarginals(prior.subarray(0, w), this.p.rows[y]);
        if (m === null) return null;
        this.work++;
        for (let x = 0; x < w; x++) newRow[y * w + x] = m[x];
      }
      for (let x = 0; x < w; x++) {
        for (let y = 0; y < h; y++) prior[y] = rowMsg[y * w + x];
        const m = this.lineMarginals(prior.subarray(0, h), this.p.cols[x]);
        if (m === null) return null;
        this.work++;
        for (let y = 0; y < h; y++) newCol[y * w + x] = m[y];
      }
      let maxDelta = 0;
      for (let i = 0; i < w * h; i++) {
        if (grid[i] !== UNKNOWN) continue;
        const nr = 0.5 * rowMsg[i] + 0.5 * newRow[i];
        const nc = 0.5 * colMsg[i] + 0.5 * newCol[i];
        maxDelta = Math.max(maxDelta, Math.abs(nr - rowMsg[i]), Math.abs(nc - colMsg[i]));
        rowMsg[i] = nr;
        colMsg[i] = nc;
      }
      if (this.overBudget) break;
      if (maxDelta < 1e-5) break;
    }
    // Combined beliefs, then the branching order: agreement first (both
    // messages on the same side, weaker one scores), disagreeing cells last
    // by combined belief, ties by index.
    const beliefs = this.bpBeliefs;
    for (let i = 0; i < w * h; i++) {
      if (grid[i] !== UNKNOWN) {
        beliefs[i] = grid[i] === FILLED ? 1 : 0;
        continue;
      }
      const r = rowMsg[i];
      const c = colMsg[i];
      const prod = r * c;
      const prodE = (1 - r) * (1 - c);
      let b = prod + prodE > 0 ? prod / (prod + prodE) : 0.5;
      beliefs[i] = Math.min(0.999, Math.max(0.001, b));
    }
    const cells: number[] = [];
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) cells.push(i);
    const score = (i: number): number => {
      const r = rowMsg[i];
      const c = colMsg[i];
      if (r > 0.5 && c > 0.5) return Math.min(r, c);
      if (r < 0.5 && c < 0.5) return Math.min(1 - r, 1 - c);
      return -1 + Math.abs(beliefs[i] - 0.5);
    };
    const firstVal = (i: number): number => {
      const r = rowMsg[i];
      const c = colMsg[i];
      if (r > 0.5 && c > 0.5) return FILLED;
      if (r < 0.5 && c < 0.5) return EMPTY;
      return beliefs[i] > 0.5 ? FILLED : EMPTY;
    };
    cells.sort((a, b) => {
      const d = score(b) - score(a);
      return d !== 0 ? d : a - b;
    });
    const order = Int32Array.from(cells);
    const orderVal = new Int8Array(cells.length);
    for (let t = 0; t < cells.length; t++) orderVal[t] = firstVal(cells[t]);
    return { order, orderVal };
  }

  /**
   * Depth-first search from a propagated grid, guided by belief propagation
   * with agreement ordering: branch on the unknown cell whose row and column
   * messages agree most strongly, trying the agreed side first (cells where
   * the messages disagree sort last, ordered by combined belief). One belief
   * run guides up to ORDER_REUSE decisions before it is refreshed. The grid
   * handed in is already propagated; `rd`/`cd` name the lines the caller's
   * last decision dirtied (null: propagate everything). Both values are
   * tried at every branch cell, so the search stays complete within the
   * work budget. Returns a solution or null.
   */
  dfs(
    grid: Int8Array,
    depth: number,
    order: Int32Array | null,
    orderVal: Int8Array | null,
    sinceBP: number,
    rd: Uint8Array | null,
    cd: Uint8Array | null,
  ): Int8Array | null {
    if (this.overBudget) return null;
    const status = this.propagate(grid, rd, cd);
    if (status === STATUS_SOLVED) return grid;
    if (status === STATUS_CONTRADICTION) return null;
    if (this.overBudget) return null;

    let ord = order;
    let ordVal = orderVal;
    if (ord === null || ordVal === null || sinceBP >= ORDER_REUSE) {
      const bp = this.runBP(grid, depth === 0 ? 15 : 10);
      if (bp === null) return null;
      if (this.overBudget) return null;
      ord = bp.order;
      ordVal = bp.orderVal;
      sinceBP = 0;
    }
    // First still-unknown cell in the order.
    let at = -1;
    for (let i = 0; i < ord.length; i++) {
      if (grid[ord[i]] === UNKNOWN) {
        at = i;
        break;
      }
    }
    if (at < 0) return null; // no unknown cell left but not solved
    const cell = ord[at];
    const { w, h } = this.p;
    const row = (cell / w) | 0;
    const col = cell % w;
    const first = ordVal[at];
    const second = first === FILLED ? EMPTY : FILLED;
    for (const v of [first, second]) {
      if (this.overBudget) return null;
      const next = grid.slice();
      next[cell] = v;
      const nrd = new Uint8Array(h);
      const ncd = new Uint8Array(w);
      nrd[row] = 1;
      ncd[col] = 1;
      const found = this.dfs(next, depth + 1, ord, ordVal, sinceBP + 1, nrd, ncd);
      if (found !== null) return found;
    }
    return null;
  }

  solve(): { grid: Int8Array; solved: boolean } {
    const grid = new Int8Array(this.p.w * this.p.h);
    const status = this.propagate(grid);
    if (status === STATUS_SOLVED) return { grid, solved: true };
    if (status === STATUS_CONTRADICTION) return { grid, solved: false };
    if (!this.overBudget) {
      const found = this.dfs(grid, 0, null, null, 0, null, null);
      if (found !== null) return { grid: found, solved: true };
    }
    // Best effort: whatever propagation settled, unknowns empty.
    return { grid, solved: false };
  }

}

// ---------------------------------------------------------------------------
// Driver: one run answers every instance in the input directory.
// ---------------------------------------------------------------------------

function gridText(p: Puzzle, grid: Int8Array): string {
  const lines: string[] = [];
  for (let y = 0; y < p.h; y++) {
    let row = '';
    for (let x = 0; x < p.w; x++) {
      row += grid[y * p.w + x] === FILLED ? '#' : '.';
    }
    lines.push(row);
  }
  return lines.join('\n') + '\n';
}

function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(inputDir).sort();
  // Work budget per puzzle, by size: larger grids get more line solves.
  // The whole set shares one global budget so a single hard puzzle cannot
  // starve the rest; budgets are work counts, never clock readings.
  let globalBudget = 0;
  const puzzles: { id: string; p: Puzzle }[] = [];
  for (const id of ids) {
    const p = parsePuzzle(readFileSync(join(inputDir, id, 'puzzle.txt'), 'utf8'));
    puzzles.push({ id, p });
    globalBudget += 6000 + 14 * p.w * p.h;
  }
  let spent = 0;
  for (const { id, p } of puzzles) {
    const area = p.w * p.h;
    // Per-puzzle share of the global budget, weighted by area, with a floor
    // so small puzzles still get a real search.
    let share = Math.round((globalBudget * area) / totalArea(puzzles));
    share = Math.max(share, 8000);
    const remaining = globalBudget - spent;
    const budget = Math.min(share, Math.max(remaining, 2000));
    const solver = new GridSolver(p, budget);
    const { grid, solved } = solver.solve();
    spent += solver.work;
    if (process.env.MAKEFUN_DEBUG) {
      process.stderr.write(
        `${id} ${p.w}x${p.h} solved=${solved} work=${solver.work} budget=${budget}\n`,
      );
    }
    mkdirSync(join(outputDir, id), { recursive: true });
    writeFileSync(join(outputDir, id, 'solution.txt'), gridText(p, grid));
  }
}

function totalArea(puzzles: { p: Puzzle }[]): number {
  let total = 0;
  for (const { p } of puzzles) total += p.w * p.h;
  return total;
}

export { parsePuzzle, verifyGrid, intersectLine, makeLineScratch, GridSolver, UNKNOWN, FILLED, EMPTY };

// Run only when invoked as a program (node main.ts), not when imported.
if (process.argv[1] !== undefined && /(^|\/)main\.ts$/.test(process.argv[1])) {
  main();
}
