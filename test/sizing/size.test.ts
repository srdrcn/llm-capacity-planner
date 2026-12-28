import fc from 'fast-check';
import { describe, expect, it } from 'vitest';
import type { CacheFormat } from '../../src/model/vllm-kv';
import { usual, type Load } from '../../src/sizing/load';
import { badCase, bestUse, capacity, fewest, paced, rated, SLOWER, verdictOf, type Rated } from '../../src/sizing/size';
import { busy } from '../../src/sizing/steady';
import { stepUs } from '../../src/sizing/step';
import { cardOf, wayOf } from '../helpers/answers';

const chat = (people: number, over: Partial<Load> = {}): Load => ({ ...usual('chat', people, true), ...over });

describe('capacity', () => {
  const way = wayOf('gpt-oss-120b', 'H100');

  it('is the most a copy takes: that much is fine, somewhat more is not', () => {
    for (const l of [chat(1), usual('documents', 1, true), usual('code', 1, true)])
      for (const w of [way, wayOf('gpt-oss-120b', 'RTX PRO 6000', 2), wayOf('glm-5', 'B300', 8)]) {
        const { perSecond, limit } = capacity(w, l);
        const fine = busy(w, l, perSecond);
        expect(fine.settles && fine.most <= fine.hold && fine.tokS >= l.tokS && fine.firstS <= l.waitS).toBe(true);
        const more = busy(w, l, perSecond * 1.01);
        const faults = { memory: !more.settles || more.most > more.hold, speed: more.tokS < l.tokS, wait: more.firstS > l.waitS, size: false };
        expect(faults[limit], limit).toBe(true);
      }
  });

  it('says what stops it', () => {
    expect(capacity(wayOf('gpt-oss-120b', 'B200'), chat(1)).limit).toBe('speed');
    expect(capacity(way, chat(1, { tokS: 1, waitS: 1000 })).limit).toBe('memory');
    expect(capacity(way, chat(1, { tokS: 1, waitS: 0.18 })).limit).toBe('wait');
    expect(capacity(way, chat(1, { longest: 5e6 }))).toEqual({ perSecond: 0, limit: 'size' });
    // Not even one person alone gets a thousand words a second, or the first of them at once.
    expect(capacity(way, chat(1, { tokS: 1000 }))).toEqual({ perSecond: 0, limit: 'speed' });
    expect(capacity(way, chat(1, { waitS: 0 }))).toEqual({ perSecond: 0, limit: 'wait' });
  });

  it('is lower on a slower engine with less memory', () => {
    const l = chat(1);
    const r = rated(way, l);
    expect(r.likely).toEqual(capacity(way, l));
    expect(r.sure).toEqual(capacity(badCase(way), l, SLOWER));
    expect(r.sure.perSecond).toBeLessThan(r.likely.perSecond / 1.2);
    expect(badCase(way).room.total).toBe(way.least);
    expect(badCase({ ...way, least: 2 * way.room.total }).room.total).toBe(way.room.total);
  });
});

describe('paced', () => {
  it('makes every step longer by the same', () => {
    fc.assert(
      fc.property(fc.double({ min: 0.3, max: 3, noNaN: true }), fc.integer({ min: 0, max: 30 }), fc.integer({ min: 0, max: 60_000 }), fc.integer({ min: 0, max: 8000 }), (pace, writing, context, reading) => {
        const s = { writing: writing + (reading ? 0 : 1), context, reading, before: reading * context };
        for (const w of [wayOf('gpt-oss-120b', 'H100'), wayOf('qwen3.5-9b', 'L40S')]) expect(stepUs(paced(w, pace).cost, s) / stepUs(w.cost, s)).toBeCloseTo(pace, 9);
      }),
    );
  });
});

describe('bestUse', () => {
  const l = chat(100);
  const made = (tp: number, sure: number, likely = sure, cache: CacheFormat = 'bf16'): Rated => ({ way: { ...wayOf('gpt-oss-120b', 'H100'), tp, cache }, sure: { perSecond: sure, limit: 'speed' }, likely: { perSecond: likely, limit: 'speed' } });

  it('copies stay within a server', () => {
    const at = (cards: number, perServer: number, tp: number) => bestUse([made(tp, 1)], cards, perServer, l);
    expect(at(8, 8, 1)).toMatchObject({ copies: 8, cards: 8, servers: 1 });
    expect(at(12, 8, 8)).toMatchObject({ copies: 1, cards: 8, servers: 1 });
    expect(at(20, 8, 4)).toMatchObject({ copies: 5, cards: 20, servers: 3 });
    expect(at(7, 4, 4)).toMatchObject({ copies: 1, cards: 4, servers: 1 });
    expect(at(7, 4, 2)).toMatchObject({ copies: 3, cards: 6, servers: 2 });
    expect([at(3, 8, 4), at(8, 4, 8)]).toEqual([undefined, undefined]);
  });

  it('takes the split that serves most for certain, then most, then the settings the engine comes with, then the smallest copy', () => {
    const best = (...ways: Rated[]) => bestUse(ways, 8, 8, l)?.way;
    expect(best(made(1, 1), made(2, 3))).toMatchObject({ tp: 2 });
    expect(best(made(1, 1, 5), made(2, 2.1, 2.1))).toMatchObject({ tp: 2 });
    expect(best(made(1, 1, 1), made(2, 2, 3))).toMatchObject({ tp: 2 });
    expect(best(made(1, 1, 1, 'fp8'), made(2, 2, 2))).toMatchObject({ tp: 2, cache: 'bf16' });
    expect(best(made(1, 1, 1, 'nvfp4'), made(1, 1, 1, 'fp8'))).toMatchObject({ cache: 'fp8' });
    expect(best(made(4, 4), made(1, 1), made(2, 2))).toMatchObject({ tp: 1 });
    expect(bestUse([made(1, 0, 0)], 8, 8, l)).toBeUndefined();
  });

  it('people follow from what each copy takes', () => {
    // 2 requests an hour of each, 15 % more in the busiest minutes: 1,565 people send one a second.
    expect(bestUse([made(1, 1, 2)], 3, 8, l)).toMatchObject({ sure: Math.floor((3 * 3600) / 2.3), likely: Math.floor((6 * 3600) / 2.3) });
  });
});

describe('fewest', () => {
  it('is enough, and no smaller number of the card is', () => {
    for (const [model, card, l] of [
      ['gpt-oss-120b', 'H100', chat(9000)],
      ['gpt-oss-120b', 'RTX PRO 5000', chat(3000)],
      ['qwen3.5-9b', 'RTX 5090', usual('documents', 700, true)],
      ['glm-5', 'B200', usual('code', 60, true)],
      ['gpt-oss-120b', 'B200', chat(1)],
    ] as const) {
      const c = cardOf(model, card);
      const ways = c.ways.map((w) => rated(w, l));
      for (const sure of [true, false]) {
        const f = fewest(ways, c.perServer, l, sure)!;
        const enough = (cards: number) => (bestUse(ways, cards, c.perServer, l)?.[sure ? 'sure' : 'likely'] ?? 0) >= l.people;
        expect(f[sure ? 'sure' : 'likely'], `${model} on the ${card}`).toBeGreaterThanOrEqual(l.people);
        expect(enough(f.cards)).toBe(true);
        for (let n = 1; n < f.cards; n++) expect(enough(n), `${n} × ${card}`).toBe(false);
      }
    }
  });

  it('a card on which the work cannot be done has no such number', () => {
    const l = chat(100, { longest: 131_072 });
    const c = cardOf('gpt-oss-120b', 'RTX 3090');
    expect(fewest(c.ways.map((w) => rated(w, l)), c.perServer, l, true)).toBeUndefined();
    // Nor has a split that needs more cards than a server holds.
    const h = cardOf('glm-5', 'B200');
    expect(fewest(h.ways.map((w) => rated(w, chat(10))), 4, chat(10), false)).toBeUndefined();
  });
});

describe('verdictOf', () => {
  it('enough in the bad case, enough if the calculation is right, or not enough', () => {
    expect([10, 11, 20, 21].map((people) => verdictOf({ sure: 10, likely: 20 }, people))).toEqual(['sure', 'likely', 'likely', 'short']);
  });
});
