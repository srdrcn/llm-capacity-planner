import fc from 'fast-check';
import { describe, expect, it } from 'vitest';
import { answerLengths, arrivalRate, BURST, drawn, lengths, promptLengths, PURPOSES, randomFrom, usual } from '../../src/sizing/load';

const mean = (v: readonly number[]) => v.reduce((a, x) => a + x, 0) / v.length;

describe('usual', () => {
  it('a model that thinks writes more before the answer, and is asked for more speed', () => {
    for (const purpose of ['chat', 'documents'] as const) {
      const [plain, thinks] = [usual(purpose, 100, false), usual(purpose, 100, true)];
      expect(thinks.answer).toBeGreaterThan(2 * plain.answer);
      expect([plain.thinking, thinks.answer - thinks.thinking]).toEqual([0, purpose === 'chat' ? 450 : 800]);
      expect(thinks.tokS).toBeGreaterThan(plain.tokS);
    }
    expect(usual('code', 100, true).answer).toBe(usual('code', 100, false).answer);
  });

  it('leaves room for the usual request and its answer', () => {
    for (const purpose of PURPOSES) {
      const l = usual(purpose, 10, true);
      expect(l.longest).toBeGreaterThan(l.prompt + l.answer);
      expect(l.thinking).toBeLessThan(l.answer);
    }
  });

  it('coding agents: the keen small team asks most by the head, and more people never ask less together', () => {
    const at = (people: number) => usual('code', people, false).perHour;
    expect([at(1), at(12), at(35), at(75), at(250), at(1000), at(50_000)]).toEqual([180, 180, 90, 50, 30, 20, 20].map((v) => expect.closeTo(v, 9)));
    let before = 0;
    for (let people = 1; people < 3000; people = Math.ceil(people * 1.07)) {
      const together = people * at(people);
      expect(together, `${people} people`).toBeGreaterThanOrEqual(before);
      before = together;
    }
  });
});

describe('arrivalRate', () => {
  it('is that of the busiest minutes of the busiest hour', () => {
    expect(arrivalRate({ people: 1800, perHour: 2 })).toBeCloseTo(BURST, 9);
  });
});

describe('lengths', () => {
  it('have the mean asked for, also where the longest are cut off', () => {
    fc.assert(
      fc.property(fc.integer({ min: 50, max: 100_000 }), fc.double({ min: 0.1, max: 2, noNaN: true }), fc.double({ min: 1.2, max: 30, noNaN: true }), fc.integer(), (m, spread, over, seed) => {
        const most = m * over;
        const l = lengths(m, spread, most);
        const random = randomFrom(seed);
        const all = Array.from({ length: 20_000 }, () => l.draw(random));
        expect(Math.max(...all)).toBeLessThanOrEqual(Math.round(most));
        expect(mean(all) / m).toBeGreaterThan(0.93);
        expect(mean(all) / m).toBeLessThan(1.07);
        expect(mean(all.map((x) => x * x)) / l.moments[1]).toBeGreaterThan(0.8);
        expect(mean(all.map((x) => x * x)) / l.moments[1]).toBeLessThan(1.25);
        expect(l.moments[0]).toBeCloseTo(m, 6);
        expect(l.moments[1]).toBeGreaterThanOrEqual(m * m * 0.999);
      }),
      { numRuns: 40, seed: 11 },
    );
  });

  it('without a spread are all alike', () => {
    const l = lengths(700, 0, 900);
    expect(l.moments).toEqual([700, 490_000, 343_000_000]);
    expect(l.draw(randomFrom(5))).toBe(700);
  });

  it('a prompt leaves room for the usual answer, and an answer for the usual prompt', () => {
    const l = { ...usual('chat', 1, true), longest: 9000 };
    const random = randomFrom(2);
    const [prompts, answers] = [promptLengths(l), answerLengths(l)];
    for (let i = 0; i < 2000; i++) {
      expect(prompts.draw(random)).toBeLessThanOrEqual(7200);
      expect(answers.draw(random)).toBeLessThanOrEqual(3000);
    }
  });
});

describe('drawn', () => {
  it('requests at random moments, as many as asked for, and the same ones again', () => {
    const l = usual('chat', 100, false);
    const { requests, arrivals } = drawn(l, 5, 2000, randomFrom(1));
    expect(requests.length / 10_000).toBeCloseTo(1, 1);
    expect(arrivals.every((t, i) => t < 2000e6 && t >= (arrivals[i - 1] ?? 0))).toBe(true);
    expect(requests.every((r) => r.answer >= 2 && r.cached <= r.prompt * 0.4)).toBe(true);
    expect(drawn(l, 5, 2000, randomFrom(1))).toEqual({ requests, arrivals });
    // Half of the gaps are shorter than 0.69 of the mean: as when people do not know of each other.
    const gaps = arrivals.slice(1).map((t, i) => (t - arrivals[i]!) / 1e6);
    expect(gaps.filter((g) => g < Math.LN2 / 5).length / gaps.length).toBeCloseTo(0.5, 1);
  });
});
