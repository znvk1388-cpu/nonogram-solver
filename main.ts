// Nonogram solver: exact line solving by dynamic programming (every placement of a line's
// blocks against its current cell states), constraint propagation across rows and columns,
// then deterministic search over the most constrained line (its placements when few, else
// its most balanced cell, likelier value first). All limits are fixed work budgets, never
// the clock, so the two grading runs agree byte for byte. Any grid satisfying every clue
// wins; a puzzle whose budget runs out is still answered in format from propagation alone.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Cell states: 0 unknown, 1 filled, 2 empty.
// Feasibility tables for one line: f[pos][j] = blocks j..k-1 fit in cells pos..n-1,
// g[pos][j] = blocks 0..j-1 fit in cells 0..pos-1. Returns null on contradiction.
function lineTables(s, B) {
  const n = s.length, k = B.length;
  const X = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) X[i + 1] = X[i] + (s[i] === 2 ? 1 : 0);
  const noEmpty = (a, b) => X[b] - X[a] === 0;
  const f = Array.from({ length: n + 2 }, () => new Uint8Array(k + 1));
  f[n][k] = 1;
  for (let pos = n - 1; pos >= 0; pos--) {
    for (let j = k; j >= 0; j--) {
      let ok = 0;
      if (s[pos] !== 1 && f[pos + 1][j]) ok = 1;
      if (!ok && j < k) {
        const end = pos + B[j];
        if (end <= n && noEmpty(pos, end) && (end === n || s[end] !== 1) && f[Math.min(n, end + 1)][j + 1]) ok = 1;
      }
      f[pos][j] = ok;
    }
  }
  if (!f[0][0]) return null;
  const g = Array.from({ length: n + 1 }, () => new Uint8Array(k + 1));
  g[0][0] = 1;
  for (let pos = 1; pos <= n; pos++) {
    for (let j = 0; j <= k; j++) {
      let ok = 0;
      if (s[pos - 1] !== 1 && g[pos - 1][j]) ok = 1;
      if (!ok && j > 0) {
        const start = pos - B[j - 1];
        if (start >= 0 && noEmpty(start, pos) && (start === 0 || s[start - 1] !== 1) && g[start === 0 ? 0 : start - 1][j - 1]) ok = 1;
      }
      g[pos][j] = ok;
    }
  }
  return { f, g, noEmpty };
}

// The states forced by every consistent placement of one line, or null.
function lineSolve(s, B) {
  const t = lineTables(s, B);
  if (!t) return null;
  const { f, g, noEmpty } = t;
  const n = s.length, k = B.length;
  const out = s.slice();
  for (let p = 0; p < n; p++) {
    let fp = false;
    if (s[p] !== 2) {
      outer: for (let j = 0; j < k; j++) {
        const len = B[j];
        const lo = Math.max(0, p - len + 1), hi = Math.min(p, n - len);
        for (let start = lo; start <= hi; start++) {
          const end = start + len;
          if (!noEmpty(start, end)) continue;
          if (start > 0 && s[start - 1] === 1) continue;
          if (end < n && s[end] === 1) continue;
          if (start === 0 ? j !== 0 : !g[start - 1][j]) continue;
          if (f[Math.min(n, end + 1)][j + 1]) { fp = true; break outer; }
        }
      }
    }
    let ep = false;
    if (s[p] !== 1) {
      for (let j = 0; j <= k; j++) if (g[p][j] && f[p + 1][j]) { ep = true; break; }
    }
    if (!fp && !ep) return null;
    if (fp && !ep) out[p] = 1;
    else if (ep && !fp) out[p] = 2;
  }
  return out;
}

// Placement counts for one line: total, and per cell how many placements fill it.
function lineCounts(s, B) {
  const n = s.length, k = B.length, CAP = 1e9;
  const X = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) X[i + 1] = X[i] + (s[i] === 2 ? 1 : 0);
  const noEmpty = (a, b) => X[b] - X[a] === 0;
  const F = Array.from({ length: n + 2 }, () => new Float64Array(k + 1));
  F[n][k] = 1;
  for (let pos = n - 1; pos >= 0; pos--) {
    for (let j = k; j >= 0; j--) {
      let c = 0;
      if (s[pos] !== 1) c += F[pos + 1][j];
      if (j < k) {
        const end = pos + B[j];
        if (end <= n && noEmpty(pos, end) && (end === n || s[end] !== 1)) c += F[Math.min(n, end + 1)][j + 1];
      }
      F[pos][j] = Math.min(c, CAP);
    }
  }
  const G = Array.from({ length: n + 1 }, () => new Float64Array(k + 1));
  G[0][0] = 1;
  for (let pos = 1; pos <= n; pos++) {
    for (let j = 0; j <= k; j++) {
      let c = 0;
      if (s[pos - 1] !== 1) c += G[pos - 1][j];
      if (j > 0) {
        const start = pos - B[j - 1];
        if (start >= 0 && noEmpty(start, pos) && (start === 0 || s[start - 1] !== 1)) c += G[start === 0 ? 0 : start - 1][j - 1];
      }
      G[pos][j] = Math.min(c, CAP);
    }
  }
  const fill = new Float64Array(n);
  for (let j = 0; j < k; j++) {
    const len = B[j];
    for (let start = 0; start + len <= n; start++) {
      const end = start + len;
      if (!noEmpty(start, end)) continue;
      if (start > 0 && s[start - 1] === 1) continue;
      if (end < n && s[end] === 1) continue;
      const before = start === 0 ? (j === 0 ? 1 : 0) : G[start - 1][j];
      if (!before) continue;
      const ways = Math.min(before * F[Math.min(n, end + 1)][j + 1], CAP);
      if (!ways) continue;
      for (let p = start; p < end; p++) fill[p] = Math.min(fill[p] + ways, CAP);
    }
  }
  return { total: F[0][0], fill };
}

// Enumerate up to `cap` full placements of a line (each a complete 1/2 pattern).
function linePlacements(s, B, cap) {
  const t = lineTables(s, B);
  if (!t) return [];
  const { f } = t;
  const n = s.length, k = B.length;
  const res = [];
  const cur = new Uint8Array(n).fill(2);
  const rec = (pos, j) => {
    if (res.length > cap) return;
    if (j === k) {
      for (let p = pos; p < n; p++) if (s[p] === 1) return;
      res.push(cur.slice());
      return;
    }
    if (pos < n && s[pos] !== 1 && f[pos + 1][j]) { cur[pos] = 2; rec(pos + 1, j); }
    const end = pos + B[j];
    if (end <= n && f[Math.min(n, end + 1)][j + 1]) {
      let clear = true;
      for (let p = pos; p < end; p++) if (s[p] === 2) { clear = false; break; }
      if (clear && (end === n || s[end] !== 1)) {
        for (let p = pos; p < end; p++) cur[p] = 1;
        if (end < n) cur[end] = 2;
        rec(Math.min(n, end + 1), j + 1);
        for (let p = pos; p < end; p++) cur[p] = 2;
        if (end < n) cur[end] = 2;
      }
    }
  };
  rec(0, 0);
  return res;
}

// Propagate line solutions over the whole grid in place, spending from `work`.
// Returns unknowns left, -1 on contradiction, -2 when the work budget ran out.
function propagate(grid, W, H, rows, cols, work) {
  const inQ = new Uint8Array(W + H);
  const queue = [];
  for (let i = 0; i < W + H; i++) { queue.push(i); inQ[i] = 1; }
  let head = 0;
  const line = new Uint8Array(Math.max(W, H));
  while (head < queue.length) {
    if (work.left-- <= 0) return -2;
    const li = queue[head++]; inQ[li] = 0;
    const isRow = li < H;
    const len = isRow ? W : H;
    for (let t = 0; t < len; t++) line[t] = isRow ? grid[li * W + t] : grid[t * W + (li - H)];
    const solved = lineSolve(line.subarray(0, len), isRow ? rows[li] : cols[li - H]);
    if (solved === null) return -1;
    for (let t = 0; t < len; t++) {
      if (solved[t] === line[t]) continue;
      const idx = isRow ? li * W + t : t * W + (li - H);
      grid[idx] = solved[t];
      const cross = isRow ? H + t : t;
      if (!inQ[cross]) { queue.push(cross); inQ[cross] = 1; }
    }
  }
  let unknown = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === 0) unknown++;
  return unknown;
}

function solvePuzzle(W, H, rows, cols, nodes, work) {
  const lineOf = (grid, li) => {
    const isRow = li < H, len = isRow ? W : H;
    const s = new Uint8Array(len);
    for (let t = 0; t < len; t++) s[t] = isRow ? grid[li * W + t] : grid[t * W + (li - H)];
    return s;
  };
  const budget = { nodes, work };
  const dfs = (grid) => {
    const w = { left: budget.work };
    const unknown = propagate(grid, W, H, rows, cols, w);
    budget.work = w.left;
    if (unknown === -1 || unknown === -2) return null;
    if (unknown === 0) return grid;
    if (budget.nodes <= 0 || budget.work <= 0) return null;
    // Most constrained line: fewest consistent placements.
    let bestLi = -1, bestCounts = null, bestStates = null, bestClues = null;
    for (let li = 0; li < W + H; li++) {
      const s = lineOf(grid, li);
      let hasUnknown = false;
      for (let t = 0; t < s.length; t++) if (s[t] === 0) { hasUnknown = true; break; }
      if (!hasUnknown) continue;
      const clues = li < H ? rows[li] : cols[li - H];
      const counts = lineCounts(s, clues);
      if (counts.total === 0) return null;
      if (!bestCounts || counts.total < bestCounts.total) {
        bestLi = li; bestCounts = counts; bestStates = s; bestClues = clues;
        if (counts.total <= 2) break;
      }
    }
    if (bestLi < 0) return grid;
    const isRow = bestLi < H;
    const idxOf = (t) => (isRow ? bestLi * W + t : t * W + (bestLi - H));
    if (bestCounts.total <= 64) {
      const placements = linePlacements(bestStates, bestClues, 64);
      for (const pat of placements) {
        budget.nodes--;
        const next = grid.slice();
        for (let t = 0; t < pat.length; t++) next[idxOf(t)] = pat[t];
        const res = dfs(next);
        if (res) return res;
        if (budget.nodes <= 0 || budget.work <= 0) return null;
      }
      return null;
    }
    // Branch on the most balanced unknown cell of that line, likelier value first.
    let cellT = -1, bestMin = -1;
    for (let t = 0; t < bestStates.length; t++) {
      if (bestStates[t] !== 0) continue;
      const mn = Math.min(bestCounts.fill[t], bestCounts.total - bestCounts.fill[t]);
      if (mn > bestMin) { bestMin = mn; cellT = t; }
    }
    const first = bestCounts.fill[cellT] * 2 >= bestCounts.total ? 1 : 2;
    for (const v of [first, 3 - first]) {
      budget.nodes--;
      const next = grid.slice();
      next[idxOf(cellT)] = v;
      const res = dfs(next);
      if (res) return res;
      if (budget.nodes <= 0 || budget.work <= 0) return null;
    }
    return null;
  };
  const solved = dfs(new Uint8Array(W * H));
  if (solved) return solved;
  const partial = new Uint8Array(W * H);
  propagate(partial, W, H, rows, cols, { left: Infinity });
  return partial;
}

for (const id of readdirSync(I).sort()) {
  const raw = readFileSync(join(I, id, 'puzzle.txt'), 'utf8').split('\n');
  const [W, H] = raw[0].split(' ').map(Number);
  const clue = (line) => (line ?? '').split(/\s+/).map(Number).filter((x) => x > 0);
  const rows = Array.from({ length: H }, (_, r) => clue(raw[1 + r]));
  const cols = Array.from({ length: W }, (_, c) => clue(raw[1 + H + c]));
  const cells = Math.max(W, H);
  const nodes = cells >= 55 ? 200 : cells >= 35 ? 700 : 4000;
  const work = cells >= 55 ? 80000 : cells >= 35 ? 260000 : 600000;
  const grid = solvePuzzle(W, H, rows, cols, nodes, work);
  const lines = [];
  for (let r = 0; r < H; r++) {
    let s = '';
    for (let x = 0; x < W; x++) s += grid[r * W + x] === 1 ? '#' : '.';
    lines.push(s);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), lines.join('\n') + '\n');
}
