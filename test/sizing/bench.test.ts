import { describe, expect, it } from 'vitest';
import { quantile, wordMs } from '../../src/sizing/bench';
import type { Engine } from '../../src/sizing/simulate';
import { wayOf } from '../helpers/answers';

describe('quantile', () => {
  it('is the value that share of them stays under', () => {
    expect([quantile([3, 1, 2], 0.5), quantile([3, 1, 2], 0), quantile([3, 1, 2], 1), quantile([4, 1, 3, 2], 0.5)]).toEqual([2, 1, 3, 3]);
  });
});

describe('wordMs', () => {
  const even: Engine = { cost: { fixed: 10_000, token: 0, write: [0, 0], read: [0, 0], look: [], word: [0, 0] }, room: { total: 1e6, fixed: 0, groups: [{ window: null, perToken: 1 }] }, stepTokens: 8192, requests: 1024 };

  it('is the time between two words of a load test, however many clients take part', () => {
    expect(wordMs(even, { prompt: 1000, answer: 100, clients: 1 })).toBeCloseTo(10, 9);
    expect(wordMs(even, { prompt: 1000, answer: 100, clients: 300, least: 0.1 })).toBeCloseTo(10, 9);
    // Less than one client is one.
    expect(wordMs(even, { prompt: 1000, answer: 100, clients: 0.2 })).toBeCloseTo(10, 9);
  });

  it('grows with the clients and with what they send, as on a real card', () => {
    const e = wayOf('gpt-oss-120b', 'H100');
    const at = (clients: number, prompt = 1024, least = 1) => wordMs(e, { prompt, answer: 1024, clients, least });
    const all = [1, 8, 32, 128].map((n) => at(n));
    all.slice(1).forEach((v, i) => expect(v).toBeGreaterThan(all[i]!));
    expect(at(32, 8192)).toBeGreaterThan(at(32) * 1.1);
    // Requests of eight tenths of the length and more: a little shorter, so a little faster.
    expect(at(32, 8192, 0.8) / at(32, 8192)).toBeGreaterThan(0.85);
    expect(at(32, 8192, 0.8)).toBeLessThan(at(32, 8192));
  });
});
