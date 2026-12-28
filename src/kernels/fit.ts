/**
 * Fits a kernel's measured times as a sum of physical terms with coefficients that are never negative: a term either
 * explains time or is left out, so the fit stays sensible beyond the sizes measured.
 */

/** Rows of a fit: `terms` numbers each, one row after the other, and the time measured for each row. */
export interface Rows {
  terms: number;
  x: number[];
  time: number[];
}

/** Solves the square system by elimination with pivots; undefined when it has no single solution. */
function solve(a: number[][], b: number[]): number[] | undefined {
  const n = b.length;
  const m = a.map((row, i) => [...row, b[i] as number]);
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(m[r]?.[c] as number) > Math.abs(m[p]?.[c] as number)) p = r;
    [m[c], m[p]] = [m[p] as number[], m[c] as number[]];
    const top = m[c] as number[];
    if (Math.abs(top[c] as number) < 1e-12) return undefined;
    for (let r = c + 1; r < n; r++) {
      const row = m[r] as number[];
      const f = (row[c] as number) / (top[c] as number);
      for (let k = c; k <= n; k++) row[k] = (row[k] as number) - f * (top[k] as number);
    }
  }
  const x = new Array<number>(n).fill(0);
  for (let r = n - 1; r >= 0; r--) {
    const row = m[r] as number[];
    let v = row[n] as number;
    for (let k = r + 1; k < n; k++) v -= (row[k] as number) * (x[k] as number);
    x[r] = v / (row[r] as number);
  }
  return x;
}

/** Non-negative least squares from the normal equations (Lawson and Hanson's active set). */
export function nnls(gram: number[][], target: number[]): number[] {
  const n = target.length;
  let x = new Array<number>(n).fill(0);
  const used = new Set<number>();
  const free = (set: ReadonlySet<number>) => {
    const at = [...set];
    const s = solve(at.map((i) => at.map((j) => gram[i]?.[j] as number)), at.map((i) => target[i] as number));
    return s && new Map(at.map((i, k) => [i, s[k] as number]));
  };
  const skipped = new Set<number>();
  for (let round = 0; round < 10 * n; round++) {
    // The term outside the sum that would lower the error most.
    let best = -1;
    let most = 1e-9;
    for (let i = 0; i < n; i++) {
      if (used.has(i) || skipped.has(i)) continue;
      const pull = (target[i] as number) - (gram[i] as number[]).reduce((a, g, j) => a + g * (x[j] as number), 0);
      if (pull > most) [best, most] = [i, pull];
    }
    if (best < 0) return x;
    used.add(best);
    for (;;) {
      const s = free(used);
      if (!s) {
        used.delete(best);
        skipped.add(best);
        break;
      }
      const negative = [...s].filter(([, v]) => v <= 0).map(([i]) => i);
      if (negative.length === 0) {
        x = x.map((_, i) => s.get(i) ?? 0);
        skipped.clear();
        break;
      }
      // Walks towards the solution until the first term reaches zero, and leaves that one out.
      const step = Math.min(...negative.map((i) => (x[i] as number) / ((x[i] as number) - (s.get(i) as number) || 1)));
      x = x.map((v, i) => (used.has(i) ? v + step * ((s.get(i) as number) - v) : 0));
      for (const i of negative) if ((x[i] as number) <= 1e-12) used.delete(i);
      if (!used.has(best)) skipped.add(best);
      if (used.size === 0) break;
    }
  }
  return x;
}

/** Errors under this share weigh the same: measurements repeat no better. */
const NOISE = 0.05;

/** The coefficients with the least relative error, large misses counting by their size and not its square. */
export function fitTimes({ terms, x, time }: Rows, rounds = 6): number[] {
  const n = time.length;
  // Each term on a scale of its own, so that nanoseconds and milliseconds do not lose each other's digits.
  const scale = new Array<number>(terms).fill(0);
  for (let i = 0; i < n; i++) for (let j = 0; j < terms; j++) scale[j] = Math.max(scale[j] as number, (x[i * terms + j] as number) / (time[i] as number));
  const s = scale.map((v) => v || 1);
  const rel = x.map((v, k) => v / (time[Math.floor(k / terms)] as number) / (s[k % terms] as number));
  const weight = new Array<number>(n).fill(1);
  let c = new Array<number>(terms).fill(0);
  for (let round = 0; round < rounds; round++) {
    const gram = Array.from({ length: terms }, () => new Array<number>(terms).fill(0));
    const target = new Array<number>(terms).fill(0);
    for (let i = 0; i < n; i++) {
      const w = weight[i] as number;
      for (let a = 0; a < terms; a++) {
        const va = (rel[i * terms + a] as number) * w;
        if (va === 0) continue;
        target[a] = (target[a] as number) + va;
        const row = gram[a] as number[];
        for (let b = a; b < terms; b++) row[b] = (row[b] as number) + va * (rel[i * terms + b] as number);
      }
    }
    for (let a = 0; a < terms; a++) for (let b = 0; b < a; b++) (gram[a] as number[])[b] = gram[b]?.[a] as number;
    c = nnls(gram.map((r) => r.map((v) => v / n)), target.map((v) => v / n));
    for (let i = 0; i < n; i++) {
      let t = 0;
      for (let j = 0; j < terms; j++) t += (rel[i * terms + j] as number) * (c[j] as number);
      weight[i] = 1 / Math.max(Math.abs(t - 1), NOISE);
    }
  }
  return c.map((v, j) => v / (s[j] as number));
}
