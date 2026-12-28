import fc from 'fast-check';
import { describe, expect, it } from 'vitest';
import { fitTimes, nnls } from '../../src/kernels/fit';
import { randomFrom } from '../../src/sizing/load';

/** The normal equations of `rows` · c = `y`. */
const normal = (rows: number[][], y: number[]) => {
  const n = rows[0]!.length;
  const of = (f: (r: number[], i: number) => number) => rows.reduce((a, r, i) => a + f(r, i), 0);
  return [Array.from({ length: n }, (_, a) => Array.from({ length: n }, (_, b) => of((r) => r[a]! * r[b]!))), Array.from({ length: n }, (_, a) => of((r, i) => r[a]! * y[i]!))] as [number[][], number[]];
};
const times = (rows: number[][], c: number[]) => rows.map((r) => r.reduce((a, v, i) => a + v * c[i]!, 0));

describe('nnls', () => {
  it('finds the solution when nothing in it is negative', () => {
    const rows = [[1, 0], [1, 1], [1, 2], [1, 5]];
    const [gram, target] = normal(rows, times(rows, [3, 2]));
    const [a, b] = nnls(gram, target);
    expect(a).toBeCloseTo(3, 9);
    expect(b).toBeCloseTo(2, 9);
  });

  it('leaves out what would need a negative coefficient, and fits the rest again', () => {
    // A line that falls: its slope stays out and the mean is left.
    const rows = [[1, 1], [1, 2], [1, 3]];
    expect(nnls(...normal(rows, [30, 20, 10]))).toEqual([20, 0]);
    // Two terms fall below zero at once: they leave one after the other, and the last term is all that stays (23 / 15).
    expect(nnls(...normal([[3, 0, 2, 1], [3, 3, 2, 2], [1, 3, 0, 3], [3, 0, 2, 1]], [3, 2, 5, 1]))).toEqual([0, 0, 0, expect.closeTo(23 / 15, 9)]);
    // The second term explains most at first and has to leave again once the third is in.
    const mixed = [[1, 0.9, 0], [0, 1, 1], [1, 1.9, 1.001], [0.2, 0.3, 0]];
    const y = [1, 0, 1, 0.2];
    const c = nnls(...normal(mixed, y));
    expect(Math.min(...c)).toBeGreaterThanOrEqual(0);
    expect(Math.max(...times(mixed, c).map((t, i) => Math.abs(t - y[i]!)))).toBeLessThan(0.05);
  });

  it('gives a term that repeats another one no part of its own', () => {
    const rows = [[1, 1], [2, 2], [3, 3]];
    const c = nnls(...normal(rows, [2, 4, 6]));
    expect(c[0]! + c[1]!).toBeCloseTo(2, 9);
    expect(Math.min(...c)).toBe(0);
    expect(nnls(...normal(rows, [-1, -2, -3]))).toEqual([0, 0]);
    // The second is the third without the first: with those two in the sum there is no single answer, so it stays out.
    expect(nnls([[1, 0, 1], [0, 1, 1], [1, 1, 2]], [3, 1, 3.5])).toEqual([2.5, 0, 0.5]);
  });

  it('is never beaten by another choice without negative numbers', () => {
    const value = fc.integer({ min: 0, max: 500 }).map((v) => v / 100);
    fc.assert(
      fc.property(fc.array(fc.tuple(value, value, value), { minLength: 5, maxLength: 12 }), fc.array(fc.integer({ min: -300, max: 500 }).map((v) => v / 100), { minLength: 12, maxLength: 12 }), fc.tuple(value, value, value), (rows, y, other) => {
        const error = (c: number[]) => times(rows, c).reduce((a, t, i) => a + (t - y[i]!) ** 2, 0);
        const c = nnls(...normal(rows, y.slice(0, rows.length)));
        expect(Math.min(...c)).toBeGreaterThanOrEqual(0);
        expect(error(c)).toBeLessThanOrEqual(error([...other]) + 1e-6);
      }),
      { numRuns: 300 },
    );
  });
});

describe('fitTimes', () => {
  /** Kernels from a microsecond to a few milliseconds: a fixed part, bytes and arithmetic. */
  const sizes = Array.from({ length: 200 }, (_, i) => [1, 2 ** (i % 20), 4 ** (i % 7) * ((i % 3) + 1)]);
  const real = [4, 0.02, 0.5];
  const rows = (time: number[]) => ({ terms: 3, x: sizes.flat(), time });

  it('finds the coefficients the times were made with', () => {
    const c = fitTimes(rows(times(sizes, real)));
    c.forEach((v, i) => expect(v / real[i]!).toBeCloseTo(1, 6));
  });

  it('stays near them with noise and a few measurements far off', () => {
    const random = randomFrom(7);
    const c = fitTimes(rows(times(sizes, real).map((t, i) => t * (0.97 + 0.06 * random()) * (i % 20 === 0 ? 4 : 1))));
    c.forEach((v, i) => expect(Math.abs(v / real[i]! - 1), `term ${i}`).toBeLessThan(0.05));
  });

  it('gives a term that never appears nothing', () => {
    expect(fitTimes({ terms: 2, x: [1, 0, 1, 0], time: [5, 5] })).toEqual([5, 0]);
  });
});
