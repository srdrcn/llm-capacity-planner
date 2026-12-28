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

/** Solves normal equations by elimination (their matrix needs no pivots); undefined when they have no single solution. */
function solve(a: number[][], b: number[]): number[] | undefined {
  const n = b.length;
  const m = a.map((row, i) => [...row, b[i] as number]);
  for (let c = 0; c < n; c++) {
    const top = m[c] as number[];
    if ((top[c] as number) < 1e-12) return undefined;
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
  const small = 1e-9 * Math.max(...target.map(Math.abs));
  let x = new Array<number>(n).fill(0);
  let used: number[] = [];
  const skipped = new Set<number>();
  for (let round = 0; round < 10 * n; round++) {
    // The term outside the sum that would lower the error most.
    const pull = target.map((t, i) => (used.includes(i) || skipped.has(i) ? 0 : t - (gram[i] as number[]).reduce((a, g, j) => a + g * (x[j] as number), 0)));
    const best = pull.indexOf(Math.max(...pull));
    if ((pull[best] as number) <= small) break;
    const before = { x, used };
    used = [...used, best];
    for (;;) {
      const s = solve(used.map((i) => used.map((j) => gram[i]?.[j] as number)), used.map((i) => target[i] as number));
      // No single solution with this term, or by rounding none above zero: the sum does without it.
      if (!s || (s[used.indexOf(best)] as number) <= 0) {
        ({ x, used } = before);
        skipped.add(best);
        break;
      }
      const next = new Array<number>(n).fill(0);
      used.forEach((i, k) => (next[i] = s[k] as number));
      // On the way to this solution some term may reach zero: the first one that does is left out.
      const [out] = used
        .filter((i) => (next[i] as number) <= 0)
        .map((i) => ({ term: i, share: (x[i] as number) / Math.max(Number.MIN_VALUE, (x[i] as number) - (next[i] as number)) }))
        .sort((a, b) => a.share - b.share);
      if (!out) {
        x = next;
        skipped.clear();
        break;
      }
      x = x.map((v, i) => (i === out.term ? 0 : v + out.share * ((next[i] as number) - v)));
      used = used.filter((i) => i !== out.term);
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
