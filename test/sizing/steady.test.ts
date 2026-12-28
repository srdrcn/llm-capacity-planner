import { describe, expect, it } from 'vitest';
import type { CacheFormat } from '../../src/model/vllm-kv';
import { quantile } from '../../src/sizing/bench';
import { drawn, promptLengths, randomFrom, usual, type Load, type Purpose } from '../../src/sizing/load';
import { roomOf, simulate, type Engine } from '../../src/sizing/simulate';
import { busy, holds } from '../../src/sizing/steady';
import type { StepCost } from '../../src/sizing/step';
import { cardOf, wayOf, type Sample } from '../helpers/answers';

const cost = (over: Partial<StepCost> = {}): StepCost => ({ fixed: 10_000, token: 0, write: [0, 0], read: [0, 0], look: [], word: [0, 0], ...over });
const engine = (over: Partial<Engine> = {}): Engine => ({ cost: cost(), room: { total: 1e6, fixed: 0, groups: [{ window: null, perToken: 1 }] }, stepTokens: 8192, requests: 1024, ...over });
const load = (over: Partial<Load> = {}): Load => ({ ...usual('chat', 100, false), promptSpread: 0, answerSpread: 0, ...over });

/** The rate a copy can just take: at the busiest moments nobody waits for a place. */
function limitOf(e: Engine, l: Load): number {
  const good = (r: number) => {
    const b = busy(e, l, r);
    return b.settles && b.most <= b.hold;
  };
  let [low, high] = [0, 1];
  while (good(high)) high *= 2;
  for (let i = 0; i < 25; i++) {
    const middle = (low + high) / 2;
    if (good(middle)) low = middle;
    else high = middle;
  }
  return low;
}

/**
 * The same stream of requests, simulated: requests at once on average and nineteen times in twenty, words a second of the
 * slowest twentieth, the first word. Answers of a few words are left out: one long prompt read meanwhile halves their speed.
 */
function measured(e: Engine, l: Load, perSecond: number) {
  const { requests, arrivals } = drawn(l, perSecond, 12_000 / perSecond, randomFrom(3));
  const s = simulate(e, requests, arrivals);
  const events = requests.flatMap((_, i) => [[s.arrived[i]!, 1], [s.done[i]!, -1]] as [number, number][]).sort((a, b) => a[0] - b[0]);
  const time: number[] = [];
  let [n, last] = [0, 0];
  const end = arrivals.at(-1)!;
  for (const [at, step] of events) {
    if (at > end) break;
    time[n] = (time[n] ?? 0) + at - last;
    last = at;
    n += step;
  }
  let [most, sum] = [0, 0];
  for (; sum < 0.95 * end; most++) sum += time[most] ?? 0;
  const speeds = requests.flatMap((r, i) => (r.answer > 200 ? [((r.answer - 1) / (s.done[i]! - s.first[i]!)) * 1e6] : []));
  const first = requests.map((r, i) => (s.first[i]! - s.arrived[i]! + 20_000 + 4 * r.prompt) / 1e6);
  return { mean: time.reduce((a, x, i) => a + i * (x ?? 0), 0) / end, most: Math.max(1, most - 1), tokS: quantile(speeds, 0.05), firstS: first.reduce((a, x) => a + x, 0) / first.length };
}

describe('against the simulation, request by request', () => {
  const cases: [Sample, string, number, CacheFormat, Purpose][] = [
    ['gpt-oss-120b', 'H100', 1, 'fp8', 'chat'],
    ['gpt-oss-120b', 'H100', 2, 'fp8', 'code'],
    ['gpt-oss-120b', 'RTX PRO 6000', 1, 'bf16', 'documents'],
    ['qwen3.5-9b', 'L40S', 1, 'bf16', 'chat'],
    ['qwen3.5-9b', 'RTX 5090', 1, 'bf16', 'documents'],
    ['glm-5', 'B300', 4, 'fp8', 'chat'],
    ['glm-5', 'B300', 8, 'fp8', 'code'],
  ];
  const all = cases.flatMap(([model, card, tp, cache, purpose]) => {
    const [e, l] = [wayOf(model, card, tp, cache), usual(purpose, 100, true)];
    const most = limitOf(e, l);
    return [0.1, 0.4, 0.8, 1].map((share) => {
      const b = busy(e, l, most * share);
      return { name: `${model} on ${tp} × ${card}, ${purpose}, ${share} of the most`, found: b, real: measured(e, { ...l, cached: b.cached }, most * share) };
    });
  });
  const ratios = (key: 'mean' | 'most' | 'tokS' | 'firstS') => all.map((c) => c.found[key] / c.real[key]);

  it.each([
    ['requests at once', 'mean', 0.03, 1.15],
    ['at the busiest moments', 'most', 0.03, 1.35],
    ['words a second at the busiest moments', 'tokS', 0.12, 1.7],
    ['the first word', 'firstS', 0.1, 1.7],
  ] as const)('%s', (_, key, typical, worst) => {
    const r = ratios(key);
    expect(Math.abs(quantile(r, 0.5) - 1)).toBeLessThan(typical);
    r.forEach((x, i) => expect(Math.max(x, 1 / x), all[i]!.name).toBeLessThan(worst));
  });
});

describe('busy', () => {
  /** Chances of `n` arrivals where `mean` are usual. */
  const poisson = (mean: number, n: number) => Array.from({ length: n }, (_, i) => mean / (i + 1)).reduce((a, x) => a * x, Math.exp(-mean));

  it('where nobody slows the others down, as many run as arrive while one is served', () => {
    // 100 words of 10 ms each: a second for everybody, whoever else is there. Reading takes no time of its own.
    const [e, l] = [engine(), load({ prompt: 1000, cached: 0, answer: 100 })];
    const b = busy(e, l, 8);
    expect(b.settles).toBe(true);
    expect(b.mean).toBeCloseTo(8, 1);
    let [sum, most] = [0, -1];
    while (sum < 0.95) sum += poisson(b.mean, ++most);
    expect([b.most, b.hold]).toEqual([most, 950]);
    expect([b.aloneTokS, b.usualTokS]).toEqual([expect.closeTo(100, 6), expect.closeTo(100, 1)]);
    expect(b.firstS).toBeLessThan(0.05);
  });

  it('one place and random arrivals: the queue every book describes', () => {
    const [e, l] = [engine({ requests: 1 }), load({ prompt: 1000, cached: 0, answer: 100 })];
    for (const share of [0.2, 0.5, 0.9]) {
      const b = busy(e, l, share / 1.000001);
      expect(b.mean, `${share}`).toBeCloseTo(share / (1 - share), 1);
      expect(b.most).toBe(Math.max(1, Math.ceil(Math.log(0.05) / Math.log(share)) - 1));
    }
    // They wait for the place, and get their words as fast as alone once they have it.
    const [idle, full] = [busy(e, l, 0.01), busy(e, l, 0.9)];
    expect(full.firstS).toBeGreaterThan(20 * idle.firstS);
    expect(full.tokS).toBeCloseTo(full.aloneTokS, 6);
  });

  it('more than the engine can finish: the queue only grows', () => {
    const b = busy(engine({ requests: 1 }), load({ prompt: 1000, answer: 100 }), 1.1);
    expect(b).toMatchObject({ settles: false, tokS: 0, firstS: Number.POSITIVE_INFINITY, hold: 1, reading: 1 });
    expect(b.aloneTokS).toBeCloseTo(100, 6);
  });

  it('an engine twice as slow takes half as many, at half the speed', () => {
    const [e, l] = [wayOf('gpt-oss-120b', 'H100'), usual('chat', 100, true)];
    const [fast, slow] = [busy(e, l, 0.4), busy(e, l, 0.2, 2)];
    expect([slow.mean, slow.most, slow.tokS * 2, slow.aloneTokS * 2]).toEqual([expect.closeTo(fast.mean, 0), fast.most, expect.closeTo(fast.tokS, -1), expect.closeTo(fast.aloneTokS, 6)]);
  });

  it('conversations stay in memory until others need the room', () => {
    const [e, l] = [wayOf('gpt-oss-120b', 'H100'), usual('chat', 100, true)];
    const most = limitOf(e, l);
    const found = [0.03, 0.5, 1].map((share) => busy(e, l, most * share).cached);
    expect(found[0]).toBeCloseTo(0.4, 2);
    expect(found[1]).toBeLessThan(0.35);
    expect(found[2]).toBeLessThan(found[1]! / 2);
    expect(busy(e, { ...l, cached: 0 }, most / 2).cached).toBe(0);
  });

  it('more people never make it faster', () => {
    const [e, l] = [wayOf('glm-5', 'B300', 8), usual('documents', 100, true)];
    const most = limitOf(e, l);
    const all = [0.02, 0.1, 0.25, 0.5, 0.75, 1].map((share) => busy(e, l, most * share));
    for (const key of ['mean', 'most', 'reading', 'firstS'] as const) all.slice(1).forEach((b, i) => expect(b[key], key).toBeGreaterThanOrEqual(all[i]![key]));
    for (const key of ['tokS', 'usualTokS'] as const) all.slice(1).forEach((b, i) => expect(b[key], key).toBeLessThanOrEqual(all[i]![key]));
  });
});

describe('holds', () => {
  it('a card that cannot hold the longest request holds none', () => {
    const e = engine({ room: { total: 39_000, fixed: 0, groups: [{ window: null, perToken: 1 }] } });
    expect(holds(e, load())).toBe(0);
    expect(busy(e, load(), 0.1)).toMatchObject({ settles: false, hold: 0 });
    expect(holds(e, load({ longest: 39_000 }))).toBe(6);
  });

  it('leaves room for a run of long conversations: they fit nineteen times in twenty', () => {
    const l = usual('documents', 100, true);
    for (const [model, card] of [['gpt-oss-120b', 'RTX PRO 6000'], ['qwen3.5-9b', 'L40S']] as const) {
      const e = cardOf(model, card).ways[0]!;
      const hold = holds(e, l);
      const random = randomFrom(9);
      const prompts = promptLengths(l);
      // A running request has written half of its answer; long answers are met more often than short ones.
      const answers = Array.from({ length: 4000 }, () => drawn(l, 1, 3, random).requests).flat().map((r) => r.answer);
      const seen = answers.flatMap((a) => Array.from({ length: Math.ceil(a / 500) }, () => a));
      const fits = Array.from({ length: 2000 }, () => {
        let sum = 0;
        for (let i = 0; i < hold; i++) sum += roomOf(e.room, prompts.draw(random) + seen[Math.floor(random() * seen.length)]! * random());
        return sum <= e.room.total;
      });
      expect(fits.filter(Boolean).length / fits.length, `${model} on the ${card}: ${hold}`).toBeGreaterThan(0.9);
      expect(fits.filter(Boolean).length / fits.length, `${model} on the ${card}: ${hold}`).toBeLessThan(0.99);
    }
  });

  it('an engine set to fewer requests takes no more', () => {
    expect(holds({ ...wayOf('qwen3.5-9b', 'B200'), requests: 16 }, usual('chat', 1, false))).toBe(16);
  });
});
