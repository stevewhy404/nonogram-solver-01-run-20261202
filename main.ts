// Nonogram solver for make.fun nonogram-solver-01-run-20261202.
//
// One program answers ten puzzles in one run. Each puzzle is solved by exact
// line solving (a dynamic program over the block placements of one line,
// keeping only the cells every consistent placement agrees on) run to a fixed
// point, then both-ways probing (try an unknown cell filled and empty; a value
// that contradicts is ruled out, cells both trials agree on are kept), then
// depth-first search with the same propagation at every node. The search
// branches on the unknown cell of the least-unknown line whose share of
// consistent placements is farthest from a coin flip, trying the value the
// line itself favours first.
//
// All budgets are counts of line solves, never the clock, and every choice is
// made in a fixed order, so two runs write the same bytes. A puzzle that is
// not finished within its budget is still answered with its best partial grid
// (unknown cells written empty), so every instance is always answered in the
// stated format.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.split(' ').map(Number);
  const clue = (l: string): number[] => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height!).map(clue);
  const cols = lines.slice(1 + height!, 1 + height! + width!).map(clue);
  return { width: width!, height: height!, rows, cols };
}

function gridText(p: Puzzle, grid: Int8Array): string {
  const out: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    for (let x = 0; x < p.width; x++) row += grid[y * p.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

/** The block lengths of one fully known line. */
function lineClue(cells: Int8Array): number[] {
  const out: number[] = [];
  let run = 0;
  for (const c of cells) {
    if (c === FILLED) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

const sameClue = (a: number[], b: number[]): boolean =>
  a.length === b.length && a.every((v, i) => v === b[i]);

type Status = 'solved' | 'stuck' | 'contradiction';

interface Frame {
  grid: Int8Array;
  dirtyR: Uint8Array;
  dirtyC: Uint8Array;
  cell: number;
  first: number;
  next: number;
}

class Solver {
  p: Puzzle;
  W: number;
  H: number;
  work = 0;
  budget = Infinity;
  outOfBudget = false;
  nodes = 0;
  // Scratch, allocated once and reused by every line solve and propagation.
  rowBuf: Int8Array;
  rowOut: Int8Array;
  colBuf: Int8Array;
  colOut: Int8Array;
  fwd: Uint8Array;
  bwd: Uint8Array;
  emptyBefore: Int32Array;
  filledBefore: Int32Array;
  canEmpty: Uint8Array;
  fillMark: Int32Array;
  fwdC: Float64Array;
  bwdC: Float64Array;
  ratios: Float64Array;

  constructor(p: Puzzle) {
    this.p = p;
    this.W = p.width;
    this.H = p.height;
    const maxL = Math.max(this.W, this.H);
    let maxK = 0;
    for (const c of [...p.rows, ...p.cols]) if (c.length > maxK) maxK = c.length;
    this.rowBuf = new Int8Array(this.W);
    this.rowOut = new Int8Array(this.W);
    this.colBuf = new Int8Array(this.H);
    this.colOut = new Int8Array(this.H);
    this.fwd = new Uint8Array((maxK + 1) * (maxL + 1));
    this.bwd = new Uint8Array((maxK + 1) * (maxL + 2));
    this.emptyBefore = new Int32Array(maxL + 1);
    this.filledBefore = new Int32Array(maxL + 1);
    this.canEmpty = new Uint8Array(maxL);
    this.fillMark = new Int32Array(maxL + 1);
    this.fwdC = new Float64Array((maxK + 1) * (maxL + 1));
    this.bwdC = new Float64Array((maxK + 1) * (maxL + 2));
    this.ratios = new Float64Array(maxL);
  }

  /**
   * Solve one line exactly. `line` holds UNKNOWN/FILLED/EMPTY per cell, `clue`
   * the block lengths. Writes into `out` every cell every placement consistent
   * with `line` agrees on (known cells copied through, unforced cells left
   * UNKNOWN). Returns false when no placement fits the known cells.
   */
  solveLine(line: Int8Array, clue: number[], out: Int8Array): boolean {
    const L = line.length;
    const k = clue.length;
    const W1 = L + 1;
    const W2 = L + 2;
    const { fwd, bwd, emptyBefore, filledBefore, canEmpty, fillMark } = this;
    // The scratch tables are reused across calls, so clear this call's
    // footprint first: the recurrences below read the boundary cells
    // fwd[j][0] and bwd[j][L], which the loops themselves never write.
    fwd.fill(0, 0, (k + 1) * W1);
    bwd.fill(0, 0, (k + 1) * W2);
    for (let i = 0; i < L; i++) {
      emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
      filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
    }
    const noEmpty = (a: number, b: number): boolean => emptyBefore[b] - emptyBefore[a] === 0;
    const noFilled = (a: number, b: number): boolean => filledBefore[b] - filledBefore[a] === 0;
    // fwd[j][i]: blocks 0..j-1 fit in cells [0, i).
    for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      const base = j * W1;
      const prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
        const s = i - len;
        if (!ok && s >= 0 && noEmpty(s, i)) {
          if (j === 1) ok = fwd[s] === 1;
          else ok = s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
        }
        fwd[base + i] = ok ? 1 : 0;
      }
    }
    if (fwd[k * W1 + L] !== 1) return false;
    // bwd[j][i]: blocks j..k-1 fit in cells [i, L).
    for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j]!;
      const base = j * W2;
      const next = (j + 1) * W2;
      for (let i = L - 1; i >= 0; i--) {
        let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
        const e = i + len;
        if (!ok && e <= L && noEmpty(i, e)) {
          if (j === k - 1) ok = bwd[k * W2 + e] === 1;
          else ok = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
        }
        bwd[base + i] = ok ? 1 : 0;
      }
    }
    canEmpty.fill(0, 0, L);
    fillMark.fill(0, 0, L + 1);
    for (let c = 0; c < L; c++) {
      if (line[c] === FILLED) continue;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
          canEmpty[c] = 1;
          break;
        }
      }
    }
    for (let j = 0; j < k; j++) {
      const len = clue[j]!;
      for (let s = 0; s + len <= L; s++) {
        if (!noEmpty(s, s + len)) continue;
        const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
        const e = s + len;
        const right =
          j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
        if (!left || !right) continue;
        fillMark[s]++;
        fillMark[e]--;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += fillMark[c];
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

  /**
   * For one line, the share of its consistent placements that fill each cell,
   * written into `out` (0..1). Counts are capped so they stay exact enough for
   * a ratio. Returns false when no placement fits the known cells. This is the
   * same forward/backward pass as solveLine, but counting placements instead
   * of testing feasibility, so a branch can be ordered by which value the
   * line itself favours.
   */
  lineRatios(line: Int8Array, clue: number[], out: Float64Array): boolean {
    const L = line.length;
    const k = clue.length;
    const W1 = L + 1;
    const W2 = L + 2;
    const CAP = 1e12;
    const { fwdC, bwdC, emptyBefore, filledBefore } = this;
    fwdC.fill(0, 0, (k + 1) * W1);
    bwdC.fill(0, 0, (k + 1) * W2);
    for (let i = 0; i < L; i++) {
      emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
      filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
    }
    const noEmpty = (a: number, b: number): boolean => emptyBefore[b] - emptyBefore[a] === 0;
    const noFilled = (a: number, b: number): boolean => filledBefore[b] - filledBefore[a] === 0;
    for (let i = 0; i <= L; i++) fwdC[i] = noFilled(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      const base = j * W1;
      const prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let n = line[i - 1] !== FILLED ? fwdC[base + i - 1] : 0;
        const s = i - len;
        if (s >= 0 && noEmpty(s, i)) {
          if (j === 1) n += fwdC[s];
          else if (s >= 1 && line[s - 1] !== FILLED) n += fwdC[prev + s - 1];
        }
        fwdC[base + i] = n > CAP ? CAP : n;
      }
    }
    const total = fwdC[k * W1 + L]!;
    if (total === 0) return false;
    for (let i = 0; i <= L; i++) bwdC[k * W2 + i] = noFilled(i, L) ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j]!;
      const base = j * W2;
      const next = (j + 1) * W2;
      for (let i = L - 1; i >= 0; i--) {
        let n = line[i] !== FILLED ? bwdC[base + i + 1] : 0;
        const e = i + len;
        if (e <= L && noEmpty(i, e)) {
          if (j === k - 1) n += bwdC[k * W2 + e];
          else if (e < L && line[e] !== FILLED) n += bwdC[next + e + 1];
        }
        bwdC[base + i] = n > CAP ? CAP : n;
      }
    }
    for (let c = 0; c < L; c++) {
      if (line[c] === FILLED) {
        out[c] = 1;
        continue;
      }
      if (line[c] === EMPTY) {
        out[c] = 0;
        continue;
      }
      let fill = 0;
      for (let j = 0; j < k; j++) {
        const len = clue[j]!;
        for (let s = 0; s + len <= L; s++) {
          if (s > c || c >= s + len) continue;
          if (!noEmpty(s, s + len)) continue;
          const left = fwdC[j * W1 + s]!;
          const right = bwdC[(j + 1) * W2 + s + len]!;
          fill += left * right;
          if (fill > CAP) fill = CAP;
        }
      }
      out[c] = fill / total;
    }
    return true;
  }

  /** Whether a fully known line matches its clue. */
  lineMatches(line: Int8Array, clue: number[]): boolean {
    return sameClue(lineClue(line), clue);
  }

  /** Whether a grid with no unknown cell satisfies every clue. */
  verify(grid: Int8Array): boolean {
    const { W, H } = this;
    const { rows, cols } = this.p;
    for (let y = 0; y < H; y++) {
      if (!sameClue(lineClue(grid.subarray(y * W, (y + 1) * W)), rows[y]!)) return false;
    }
    const col = new Int8Array(H);
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) col[y] = grid[y * W + x]!;
      if (!sameClue(lineClue(col), cols[x]!)) return false;
    }
    return true;
  }

  /**
   * Line solving to a fixed point on `grid` (changed in place), starting from
   * the dirty lines given. Only lines that change re-solve their perpendicular
   * lines, so a single guessed cell costs a few line solves instead of a full
   * pass. Returns 'solved' when no unknown cell is left and every clue holds,
   * 'stuck' when nothing more moves (or the work budget ran out), and
   * 'contradiction' when some line cannot fit its clue.
   */
  propagate(grid: Int8Array, dirtyR: Uint8Array, dirtyC: Uint8Array): Status {
    const { W, H } = this;
    const { rows, cols } = this.p;
    // Plain arrays: a line can be queued again each time one of its cells is
    // settled, so a fixed-size queue would overflow (a typed array would drop
    // the push silently and the reader would see undefined).
    const qR: number[] = [];
    const qC: number[] = [];
    let qrHead = 0;
    let qrTail = 0;
    let qcHead = 0;
    let qcTail = 0;
    for (let y = 0; y < H; y++) if (dirtyR[y]) qR[qrTail++] = y;
    for (let x = 0; x < W; x++) if (dirtyC[x]) qC[qcTail++] = x;
    while (qrHead < qrTail || qcHead < qcTail) {
      while (qrHead < qrTail) {
        const y = qR[qrHead++]!;
        dirtyR[y] = 0;
        let unk = 0;
        for (let x = 0; x < W; x++) {
          const v = grid[y * W + x]!;
          this.rowBuf[x] = v;
          if (v === UNKNOWN) unk++;
        }
        if (unk === 0) {
          if (!this.lineMatches(this.rowBuf, rows[y]!)) return 'contradiction';
          continue;
        }
        if (++this.work > this.budget) {
          this.outOfBudget = true;
          return 'stuck';
        }
        if (!this.solveLine(this.rowBuf, rows[y]!, this.rowOut)) return 'contradiction';
        for (let x = 0; x < W; x++) {
          if (this.rowOut[x] !== this.rowBuf[x]) {
            grid[y * W + x] = this.rowOut[x]!;
            if (!dirtyC[x]) {
              dirtyC[x] = 1;
              qC[qcTail++] = x;
            }
          }
        }
      }
      while (qcHead < qcTail) {
        const x = qC[qcHead++]!;
        dirtyC[x] = 0;
        let unk = 0;
        for (let y = 0; y < H; y++) {
          const v = grid[y * W + x]!;
          this.colBuf[y] = v;
          if (v === UNKNOWN) unk++;
        }
        if (unk === 0) {
          if (!this.lineMatches(this.colBuf, cols[x]!)) return 'contradiction';
          continue;
        }
        if (++this.work > this.budget) {
          this.outOfBudget = true;
          return 'stuck';
        }
        if (!this.solveLine(this.colBuf, cols[x]!, this.colOut)) return 'contradiction';
        for (let y = 0; y < H; y++) {
          if (this.colOut[y] !== this.colBuf[y]) {
            grid[y * W + x] = this.colOut[y]!;
            if (!dirtyR[y]) {
              dirtyR[y] = 1;
              qR[qrTail++] = y;
            }
          }
        }
      }
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    return this.verify(grid) ? 'solved' : 'contradiction';
  }

  /** Dirty flags for one changed cell's row and column only. */
  singleDirty(y: number, x: number): { r: Uint8Array; c: Uint8Array } {
    const r = new Uint8Array(this.H);
    const c = new Uint8Array(this.W);
    r[y] = 1;
    c[x] = 1;
    return { r, c };
  }

  /** Dirty flags for every line. */
  allDirty(): { r: Uint8Array; c: Uint8Array } {
    return { r: new Uint8Array(this.H).fill(1), c: new Uint8Array(this.W).fill(1) };
  }

  /**
   * Copy the cells `src` settles into `grid` and return the dirty flags of
   * the lines those cells touch.
   */
  adopt(grid: Int8Array, src: Int8Array): { r: Uint8Array; c: Uint8Array } {
    const { W, H } = this;
    const r = new Uint8Array(H);
    const c = new Uint8Array(W);
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] !== src[i]) {
        grid[i] = src[i]!;
        r[(i / W) | 0] = 1;
        c[i % W] = 1;
      }
    }
    return { r, c };
  }

  /**
   * Probing on `grid` (changed in place): every unknown cell tried filled and
   * empty on a copy. A value that contradicts is ruled out, the cells both
   * trials agree on are kept, and passes repeat while anything moves. Stops
   * at `cap` work or when a pass moves nothing.
   */
  probe(grid: Int8Array, cap: number): Status {
    const { W } = this;
    for (;;) {
      let changed = false;
      for (let cell = 0; cell < grid.length; cell++) {
        if (grid[cell] !== UNKNOWN) continue;
        if (this.work >= cap) return 'stuck';
        const y = (cell / W) | 0;
        const x = cell % W;
        const gA = grid.slice();
        gA[cell] = FILLED;
        const dA = this.singleDirty(y, x);
        const sA = this.propagate(gA, dA.r, dA.c);
        if (this.outOfBudget) return 'stuck';
        if (sA === 'solved') {
          grid.set(gA);
          return 'solved';
        }
        const gB = grid.slice();
        gB[cell] = EMPTY;
        const dB = this.singleDirty(y, x);
        const sB = this.propagate(gB, dB.r, dB.c);
        if (this.outOfBudget) return 'stuck';
        if (sB === 'solved' && sA === 'contradiction') {
          grid.set(gB);
          return 'solved';
        }
        if (sA === 'contradiction' && sB === 'contradiction') return 'contradiction';
        if (sA === 'contradiction') {
          const d = this.adopt(grid, gB);
          changed = true;
          const s = this.propagate(grid, d.r, d.c);
          if (this.outOfBudget) return 'stuck';
          if (s !== 'stuck') return s;
        } else if (sB === 'contradiction') {
          const d = this.adopt(grid, gA);
          changed = true;
          const s = this.propagate(grid, d.r, d.c);
          if (this.outOfBudget) return 'stuck';
          if (s !== 'stuck') return s;
        } else {
          let any = false;
          for (let i = 0; i < grid.length; i++) {
            if (grid[i] === UNKNOWN && gA[i] !== UNKNOWN && gA[i] === gB[i]) {
              grid[i] = gA[i]!;
              any = true;
            }
          }
          if (any) {
            changed = true;
            const d = this.allDirty();
            const s = this.propagate(grid, d.r, d.c);
            if (this.outOfBudget) return 'stuck';
            if (s !== 'stuck') return s;
          }
        }
      }
      if (!changed) return 'stuck';
    }
  }

  /**
   * The cell to branch on and the value to try first: the line with the fewest
   * unknown cells, and within it the unknown cell whose share of consistent
   * placements is farthest from a coin flip, tried in the direction the line
   * itself favours. A branch the line nearly forces costs almost nothing to
   * be wrong about, and the majority value is the better first guess.
   */
  branchChoice(grid: Int8Array): { cell: number; first: number } {
    const { W, H } = this;
    let bestLine = -1;
    let bestCount = Infinity;
    let bestIsRow = true;
    for (let y = 0; y < H; y++) {
      let n = 0;
      for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) n++;
      if (n > 0 && n < bestCount) {
        bestCount = n;
        bestLine = y;
        bestIsRow = true;
      }
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) n++;
      if (n > 0 && n < bestCount) {
        bestCount = n;
        bestLine = x;
        bestIsRow = false;
      }
    }
    if (bestLine < 0) return { cell: -1, first: FILLED };
    const { rows, cols } = this.p;
    const line = bestIsRow ? this.rowBuf : this.colBuf;
    const clue = bestIsRow ? rows[bestLine]! : cols[bestLine]!;
    const L = bestIsRow ? W : H;
    for (let i = 0; i < L; i++) line[i] = bestIsRow ? grid[bestLine * W + i]! : grid[i * W + bestLine]!;
    if (!this.lineRatios(line, clue, this.ratios)) return { cell: -1, first: FILLED };
    let cell = -1;
    let bestSkew = -1;
    let first = FILLED;
    for (let i = 0; i < L; i++) {
      if (line[i] !== UNKNOWN) continue;
      const r = this.ratios[i]!;
      const skew = Math.abs(r - 0.5);
      if (skew > bestSkew) {
        bestSkew = skew;
        cell = bestIsRow ? bestLine * W + i : i * W + bestLine;
        first = r >= 0.5 ? FILLED : EMPTY;
      }
    }
    return { cell, first };
  }

  /**
   * Depth-first search for one solution, iterative so a deep search cannot
   * overflow the call stack. Returns the solved grid, null when the tree is
   * exhausted, or 'abort' when the work budget ran out.
   */
  search(root: Int8Array): Int8Array | null | 'abort' {
    const { W, H } = this;
    const d0 = this.allDirty();
    const stack: Frame[] = [{ grid: root, dirtyR: d0.r, dirtyC: d0.c, cell: -1, first: FILLED, next: 0 }];
    while (stack.length > 0) {
      const f = stack[stack.length - 1]!;
      if (f.cell === -1) {
        this.nodes++;
        const s = this.propagate(f.grid, f.dirtyR, f.dirtyC);
        if (this.outOfBudget) return 'abort';
        if (s === 'solved') return f.grid;
        if (s === 'contradiction') {
          stack.pop();
          continue;
        }
        const choice = this.branchChoice(f.grid);
        if (choice.cell < 0) {
          stack.pop();
          continue;
        }
        f.cell = choice.cell;
        f.first = choice.first;
        f.next = 0;
      }
      if (f.next < 2) {
        const value = f.next === 0 ? f.first : 3 - f.first;
        f.next++;
        const child = f.grid.slice();
        child[f.cell] = value;
        const y = (f.cell / W) | 0;
        const x = f.cell % W;
        const d = this.singleDirty(y, x);
        stack.push({ grid: child, dirtyR: d.r, dirtyC: d.c, cell: -1, first: FILLED, next: 0 });
      } else {
        stack.pop();
      }
    }
    return null;
  }
}

function countUnknown(grid: Int8Array): number {
  let n = 0;
  for (const v of grid) if (v === UNKNOWN) n++;
  return n;
}

/** Solve one puzzle; always returns a grid (partial when the budget runs out). */
function solvePuzzle(p: Puzzle): { grid: Int8Array; status: string; work: number; nodes: number } {
  const solver = new Solver(p);
  const cells = p.width * p.height;
  // Work budgets, sized so the whole set stays far inside the 60-second wall
  // even if every puzzle burned its full cap: the large (60-70) puzzles do not
  // yield to line solving, probing or this search within any budget that fits
  // the wall, so they get a token search and are answered with their partial
  // grid instead of eating the set's time. Measured on the practice set: a
  // medium puzzle solves in ~76k work (probe-heavy), a small one in under
  // 1k, and a large one burns ~22k work a second without solving.
  if (cells <= 900) solver.budget = 20_000;
  else if (cells <= 2600) solver.budget = 300_000;
  else solver.budget = 5_000;
  const grid = new Int8Array(cells);
  const d0 = solver.allDirty();
  let status: Status = solver.propagate(grid, d0.r, d0.c);
  if (status === 'solved') return { grid, status, work: solver.work, nodes: solver.nodes };
  const unk = countUnknown(grid);
  if (unk > 0 && unk <= 2500 && !solver.outOfBudget) {
    const probeCap = Math.min(solver.budget, solver.work + Math.floor(solver.budget * 0.6));
    status = solver.probe(grid, probeCap);
    if (status === 'solved') return { grid, status, work: solver.work, nodes: solver.nodes };
  }
  if (!solver.outOfBudget) {
    const r = solver.search(grid);
    if (r && r !== 'abort') return { grid: r, status: 'solved', work: solver.work, nodes: solver.nodes };
    if (r === 'abort') return { grid, status: 'aborted', work: solver.work, nodes: solver.nodes };
  }
  return { grid, status: solver.outOfBudget ? 'aborted' : status, work: solver.work, nodes: solver.nodes };
}

const DEBUG = process.env.NONO_DEBUG === '1';

function main(): void {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  for (const id of readdirSync(I).sort()) {
    try {
      const p = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
      const r = solvePuzzle(p);
      if (DEBUG) {
        console.error(`${id} ${p.width}x${p.height} status=${r.status} work=${r.work} nodes=${r.nodes}`);
      }
      mkdirSync(join(O, id), { recursive: true });
      writeFileSync(join(O, id, 'solution.txt'), gridText(p, r.grid));
    } catch (e) {
      // Never leave an instance unanswered: fall back to an empty grid.
      // If even the fallback cannot be built, skip this instance rather than
      // letting one bad instance kill the whole set.
      try {
        const lines = readFileSync(join(I, id, 'puzzle.txt'), 'utf8').trim().split('\n');
        const [width, height] = lines[0]!.split(' ').map(Number);
        if (DEBUG) console.error(`${id} ERROR ${String(e)}`);
        mkdirSync(join(O, id), { recursive: true });
        writeFileSync(
          join(O, id, 'solution.txt'),
          Array.from({ length: height! }, () => '.'.repeat(width!)).join('\n') + '\n',
        );
      } catch (e2) {
        if (DEBUG) console.error(`${id} FALLBACK FAILED ${String(e2)}`);
      }
    }
  }
}

main();
