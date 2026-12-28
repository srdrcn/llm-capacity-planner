import fc from 'fast-check';
import { describe, expect, it } from 'vitest';
import { costOf, curveOf, fitted, forBudget, optionOf, partsOf, purchaseOf, ranked, rater, serviceOf, toBuy, UNMEASURED, useOf, type Option, type Priced } from '../../src/sizing/advice';
import { usual, type Load } from '../../src/sizing/load';
import { bestUse, rated } from '../../src/sizing/size';
import type { CardAnswer } from '../../src/web/model';
import { answerOf, cardOf } from '../helpers/answers';

const chat = (people: number, over: Partial<Load> = {}): Load => ({ ...usual('chat', people, true), ...over });
const card = (over: Partial<Priced> = {}): Priced => ({ soldIn: 1, perServer: 4, memoryGB: 96, priceUsd: 10_000, ...over });
const gpt = answerOf('gpt-oss-120b').cards;

describe('fitted', () => {
  it('nothing is longer than what the model was made to read', () => {
    const l = usual('documents', 10, true);
    expect(fitted(l)).toEqual(l);
    expect(fitted(l, 262_144)).toEqual(l);
    expect(fitted(l, 8192)).toMatchObject({ longest: 8192, answer: 2300, thinking: 1500, prompt: 5892 });
    expect(fitted(l, 2000)).toMatchObject({ longest: 2000, answer: 1000, thinking: 1000, prompt: 1000 });
  });
});

describe('rater', () => {
  it('works out what a copy takes once for a kind of load, whoever and however many ask', () => {
    const rate = rater();
    const h100 = cardOf('gpt-oss-120b', 'H100');
    const first = rate(h100, chat(100));
    expect(first).toEqual(h100.ways.map((w) => rated(w, chat(100))));
    expect(rate(h100, chat(9000, { perHour: 7 }))).toBe(first);
    expect(rate(h100, chat(100, { prompt: 7000 }))).not.toBe(first);
    expect(rate(cardOf('gpt-oss-120b', 'H200'), chat(100))).not.toBe(first);
  });

  it('a machine measured twice as fast takes more, and less has to be left open', () => {
    const h100 = cardOf('gpt-oss-120b', 'B200');
    const [usually, measured] = [rater(UNMEASURED)(h100, chat(1))[0]!, rater({ pace: 0.5, slower: 1.1 })(h100, chat(1))[0]!];
    expect(measured.likely.perSecond).toBeGreaterThan(1.5 * usually.likely.perSecond);
    expect(measured.sure.perSecond / measured.likely.perSecond).toBeGreaterThan(usually.sure.perSecond / usually.likely.perSecond);
  });
});

describe('what it costs', () => {
  it('cards sold only in a full server are bought by the server', () => {
    expect([toBuy({ soldIn: 8 }, 1), toBuy({ soldIn: 8 }, 8), toBuy({ soldIn: 8 }, 9), toBuy({ soldIn: 1 }, 9)]).toEqual([8, 8, 16, 9]);
    expect(purchaseOf(card({ soldIn: 8, perServer: 8, memoryGB: 180, priceUsd: 40_000 }), 2)).toEqual({ cards: 8, servers: 1, cardsUsd: 320_000, serversUsd: 8000 + 8 * 180 * 100 });
  });

  /**
   * Complete machines with the price of their cards (docs/web.md): what the vendors ask against cards at market price
   * and the rule for the rest. The rule has to stay as near to them as the page says.
   */
  it.each([
    ['1 × RTX PRO 5000, 128 GB of memory', 1, 48, 8500, 21_800],
    ['1 × RTX PRO 6000, 256 GB', 1, 96, 16_000, 39_150],
    ['1 × RTX PRO 6000, 128 GB', 1, 96, 16_000, 29_100],
    ['2 × RTX PRO 6000 Max-Q, 512 GB', 2, 96, 16_000, 65_250],
    ['4 × RTX PRO 6000 Max-Q, 768 GB', 4, 96, 16_000, 111_750],
    ['8 × RTX PRO 6000 Server Edition, 1.5 TB', 8, 96, 17_000, 237_500],
    ['HGX B200, 8 cards', 8, 180, 40_000, 477_500],
    ['HGX B300, 8 cards', 8, 288, 45_000, 598_000],
  ])('%s', (_, cards, memoryGB, priceUsd, offer) => {
    const usd = costOf(card({ memoryGB, priceUsd, perServer: 8 }), cards, 'buy')!;
    expect(Math.abs(usd / offer - 1)).toBeLessThan(0.16);
  });

  it('a server at the price somebody was offered, or already there', () => {
    expect(purchaseOf(card({ serverUsd: 12_000 }), 5)).toEqual({ cards: 5, servers: 2, cardsUsd: 50_000, serversUsd: 24_000 });
    expect(costOf(card({ serverUsd: 0 }), 5, 'buy')).toBe(50_000);
  });

  it('renting is by the card and the hour, where anybody rents it out', () => {
    expect(costOf(card({ soldIn: 8, rent: { low: 1, usual: 2.5, clouds: 3 } }), 3, 'rent')).toBe(7.5);
    expect(costOf(card(), 3, 'rent')).toBeUndefined();
  });
});

describe('optionOf and ranked', () => {
  const l = chat(2000);
  const rate = rater();
  const options = gpt.map((c) => optionOf(c, rate(c, l), l, 'buy'));

  it('the fewest cards of each, and their price', () => {
    for (const o of options) {
      expect(o.sure ? o.usd : undefined, o.card.name).toBe(o.sure && costOf(o.card, o.sure.cards, 'buy'));
      expect(o.sure?.cards ?? Infinity).toBeGreaterThanOrEqual(o.likely?.cards ?? 0);
    }
    const never = optionOf(cardOf('glm-5', 'H100'), [], l, 'buy');
    expect(never).toEqual({ card: cardOf('glm-5', 'H100') });
    expect(optionOf(cardOf('gpt-oss-120b', 'H100'), rate(cardOf('gpt-oss-120b', 'H100'), l), l, 'rent').usd).toBeCloseTo(options.find((o) => o.card.name === 'H100')!.sure!.cards * 3.72, 6);
  });

  const option = (name: string, usd: number | undefined, partial = false, cards = 1): Option => ({ card: { name, partial } as CardAnswer, ...(cards ? { sure: { cards } as Option['sure'] & object } : {}), ...(usd === undefined ? {} : { usd }) });
  const order = (...o: Option[]) => ranked(o).map((x) => x.card.name);

  it('the cheapest first; one less tried has to be a fifth cheaper', () => {
    expect(order(option('b', 200), option('a', 100))).toEqual(['a', 'b']);
    expect(order(option('new', 85, true), option('known', 100))).toEqual(['known', 'new']);
    expect(order(option('new', 75, true), option('known', 100))).toEqual(['new', 'known']);
  });

  it('those without a price come last, the fewest cards first', () => {
    const none: Option = { card: { name: 'never' } as CardAnswer };
    const likely: Option = { card: { name: 'perhaps' } as CardAnswer, likely: { cards: 3 } as Option['likely'] & object };
    expect(order(none, likely, none, option('unpriced', undefined, false, 2), option('a', 100))).toEqual(['a', 'unpriced', 'perhaps', 'never', 'never']);
    expect(order(option('two', 100, false, 2), option('one', 100, false, 1))).toEqual(['one', 'two']);
  });
});

describe('forBudget', () => {
  const l = chat(100);
  const rate = rater();
  const priced = gpt.map((c) => ({ card: c, ways: rate(c, l) }));

  it('the card and the number of it that serve most people for the money', () => {
    for (const pay of ['buy', 'rent'] as const)
      for (const usd of pay === 'buy' ? [27_000, 100_000, 390_000, 1_000_000] : [3, 20, 110]) {
        const best = forBudget(priced, usd, l, pay)!;
        expect(best.usd).toBeLessThanOrEqual(usd);
        expect(best.usd).toBeCloseTo(costOf(best.card, best.fleet.cards, pay)!, 6);
        // Every card in every number that the money pays for.
        const most = Math.max(...priced.flatMap(({ card: c, ways }) => Array.from({ length: 150 }, (_, i) => ((costOf(c, i + 1, pay) ?? Infinity) <= usd ? (bestUse(ways, i + 1, c.perServer, l)?.sure ?? 0) : 0))));
        expect(best.fleet.sure, `${usd} $ ${pay}`).toBe(most);
      }
  });

  it('no card for too little money, and none that nobody rents out', () => {
    expect(forBudget(priced, 5000, l, 'buy')).toBeUndefined();
    expect(forBudget(priced.map((p) => ({ ...p, card: { ...p.card, rent: undefined } })), 1000, l, 'rent')).toBeUndefined();
  });

  it('of cards that serve as many the cheaper one', () => {
    const h100 = cardOf('gpt-oss-120b', 'H100');
    const dear = { ...h100, id: 'dear', priceUsd: h100.priceUsd + 100 };
    const ways = rate(h100, l);
    expect(forBudget([{ card: dear, ways }, { card: h100, ways }], 50_000, l, 'buy')!.card).toBe(h100);
  });

  it('never pays for more than there is money for', () => {
    fc.assert(
      fc.property(fc.record({ soldIn: fc.constantFrom(1, 8), perServer: fc.constant(8), memoryGB: fc.integer({ min: 16, max: 288 }), priceUsd: fc.integer({ min: 500, max: 50_000 }) }), fc.integer({ min: 1000, max: 3_000_000 }), (p, usd) => {
        const c = { ...cardOf('gpt-oss-120b', 'B200'), ...p };
        const got = forBudget([{ card: c, ways: [{ ...rate(c, l)[0]!, likely: { perSecond: 1, limit: 'speed' }, sure: { perSecond: 1, limit: 'speed' } }] }], usd, l, 'buy');
        const cards = got?.fleet.cards ?? 0;
        if (got) expect(costOf(c, cards, 'buy')).toBeLessThanOrEqual(usd);
        expect(costOf(c, cards + p.soldIn, 'buy')).toBeGreaterThan(usd);
      }),
    );
  });
});

describe('what people get', () => {
  const h100 = cardOf('gpt-oss-120b', 'H100');
  const l = chat(900);
  const ways = rater()(h100, l);
  const fleet = useOf(ways, 4, h100, l)!;

  it('the verdict, and a copy at the busiest moments', () => {
    const s = serviceOf(fleet, l);
    expect(s.verdict).toBe(fleet.sure >= 900 ? 'sure' : fleet.likely >= 900 ? 'likely' : 'short');
    expect(s.bad.tokS).toBeLessThan(s.usual.tokS / 1.25);
    expect(s.bad.hold).toBeLessThanOrEqual(s.usual.hold);
    expect(serviceOf(fleet, { ...l, people: 100_000 })).toMatchObject({ verdict: 'short', usual: { settles: false } });
  });

  it('the speed falls as people come', () => {
    const curve = curveOf(fleet, l);
    expect(curve.map((p) => p.people)).toContain(900);
    expect(curve.at(-1)!.people).toBeGreaterThanOrEqual(fleet.likely * 1.24);
    curve.slice(1).forEach((p, i) => {
      expect(p.people).toBeGreaterThan(curve[i]!.people);
      expect(p.tokS).toBeLessThanOrEqual(curve[i]!.tokS * 1.001);
    });
    for (const p of curve) expect(p.badTokS).toBeLessThanOrEqual(p.tokS);
    // Far more people than the cards take: the curve ends at nothing.
    const crowd = curveOf(fleet, { ...l, people: 50 * fleet.likely });
    expect(crowd.at(-1)).toEqual({ people: 50 * fleet.likely * 1.1, tokS: 0, badTokS: 0 });
  });

  it('what its memory holds', () => {
    const parts = partsOf(h100, fleet);
    expect([parts.tp, parts.small]).toEqual([fleet.way.tp, fleet.way.small]);
    expect(parts.weights + parts.kept + parts.room.total).toBeGreaterThan(80e9);
  });
});
