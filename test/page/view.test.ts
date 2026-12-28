import { describe, expect, it } from 'vitest';
import { START, type State } from '../../src/page/state';
import { countOf, growthOf, MONTH, monthsToEven, priced, shownOf, TIMES, viewOf, type View } from '../../src/page/view';
import { costOf, rater, type Option } from '../../src/sizing/advice';
import { usual } from '../../src/sizing/load';
import type { CardAnswer } from '../../src/web/model';
import { answerOf, cardOf, type Sample } from '../helpers/answers';

/** What it keeps is of one model only. */
const raters: Record<Sample, ReturnType<typeof rater>> = { 'gpt-oss-120b': rater(), 'qwen3.5-9b': rater(), 'glm-5': rater() };
const rate = raters['gpt-oss-120b'];
const state = (over: Partial<State> = {}): State => ({ ...START, ...over });
const view = (over: Partial<State> = {}, sample: Sample = 'gpt-oss-120b'): View => viewOf(state(over), answerOf(sample), raters[sample]);

describe('what is proposed', () => {
  it('the cheapest card that is enough for certain, and how many of it', () => {
    const v = view();
    expect(v.options.map((o) => o.card.name).sort()).toEqual(['B200', 'H100', 'H200', 'L40S', 'RTX PRO 5000', 'RTX PRO 6000']);
    expect(v.best).toEqual({ card: v.options[0]!.card, cards: v.options[0]!.sure!.cards });
    expect(v.shown).toMatchObject({ card: v.best!.card, cards: v.best!.cards, service: { verdict: 'sure' } });
    expect(v.shown).not.toHaveProperty('obstacle');
    // Everything cheaper than it was not enough.
    for (const o of v.options.slice(1)) expect(o.usd ?? Number.POSITIVE_INFINITY).toBeGreaterThanOrEqual(v.options[0]!.usd! / 1.25);
  });

  it('more people need more of it, never fewer', () => {
    const counts = [50, 200, 1000, 5000, 20_000].map((people) => {
      const v = view({ people, card: 'h200' });
      expect(v.shown!.service!.verdict).toBe('sure');
      return v.shown!.cards;
    });
    expect(counts).toEqual([...counts].sort((a, b) => a - b));
    expect(counts.at(-1)!).toBeGreaterThan(counts[0]!);
  });

  it('a card picked by hand, with as many as it needs, or so many as are picked; a link may leave out the end of its name', () => {
    const h200 = cardOf('gpt-oss-120b', 'H200');
    for (const card of ['h200', h200.id]) expect(view({ card, people: 3000 }).shown).toMatchObject({ card: { name: 'H200' }, cards: view({ people: 3000 }).options.find((o) => o.card.name === 'H200')!.sure!.cards });
    expect(view({ card: 'h200', cards: 1, people: 5000 }).shown).toMatchObject({ cards: 1, service: { verdict: 'short' } });
    // One nobody knows is as if none was picked.
    expect(view({ card: 'x9' }).shown).toEqual(view().shown);
    // One that is not among the proposed ones can be looked at too.
    expect(view({ card: 'a100' }).shown!.card.name).toBe('A100');
    expect(view({ card: 'a100' }).best!.card.name).not.toBe('A100');
  });

  it('fewer of the same card, where they are enough for people who take their words more slowly', () => {
    const { shown, load } = view({ people: 3000 });
    const slowly = shown!.slowly!;
    expect(slowly.tokS).toBeCloseTo((load.tokS * 2) / 3, 9);
    expect(slowly.cards).toBeLessThan(shown!.cards);
    // As if that had been asked for.
    expect(slowly).toMatchObject((({ cards, buyUsd, rentUsd }) => ({ cards, buyUsd, rentUsd }))(view({ people: 3000, card: shown!.card.id, own: { tokS: slowly.tokS } }).shown!));
    // One card cannot become fewer; those in eights only by eight.
    expect(view().shown).not.toHaveProperty('slowly');
    expect(view({ card: 'b200', people: 2000 }).shown).not.toHaveProperty('slowly');
    // A number that was picked or can be paid for stands.
    for (const over of [{ cards: 6 }, { mode: 'own', cards: 6 }, { mode: 'budget', usd: 200_000 }] as Partial<State>[]) expect(view({ people: 3000, ...over }).shown).not.toHaveProperty('slowly');
    const { rent: _, ...unrented } = shown!.card;
    expect(viewOf(state({ people: 3000 }), { ...answerOf('gpt-oss-120b'), cards: [unrented] }, rate).shown!.slowly).not.toHaveProperty('rentUsd');
  });

  it('for one’s own cards: one to begin with, then as many as one has', () => {
    expect(view({ mode: 'own', people: 3000 }).shown!.cards).toBe(1);
    expect(view({ mode: 'own', card: 'l40s', cards: 6 }).shown).toMatchObject({ cards: 6, card: { name: 'L40S' } });
  });

  it('for a sum of money: the cards that serve most people, bought or rented by the month', () => {
    const buy = view({ mode: 'budget', usd: 100_000 });
    expect(costOf(buy.best!.card, buy.best!.cards, 'buy')).toBeLessThanOrEqual(100_000);
    expect(buy.shown).toMatchObject({ card: buy.best!.card, cards: buy.best!.cards });
    const rent = view({ mode: 'budget', usd: 10_000, pay: 'rent' });
    expect(rent.shown!.rentUsd!).toBeLessThanOrEqual(10_000);
    expect(rent.shown!.rentUsd!).toBeCloseTo(rent.shown!.card.rent!.usual * MONTH * rent.shown!.cards, 6);
    // Too little for anything: nothing to show, but what there is stays known.
    const poor = view({ mode: 'budget', usd: 500 });
    expect(poor).not.toHaveProperty('best');
    expect(poor).not.toHaveProperty('shown');
    expect(poor.options.length).toBeGreaterThan(3);
  });

  it('a card that is never enough is shown with one', () => {
    const h100 = view({ card: 'h100' }, 'glm-5');
    expect(h100.shown).toMatchObject({ cards: 1, obstacle: { why: 'fit' } });
    expect(countOf(h100.shown!.option)).toBeUndefined();
    expect(view({ card: 'l40s' }, 'glm-5').shown).toMatchObject({ cards: 1, obstacle: { why: 'engine' } });
  });

  it('nothing when no card can do the work, unless one is picked', () => {
    const v = view({ own: { tokS: 500 } });
    expect(v).not.toHaveProperty('best');
    expect(v).not.toHaveProperty('shown');
    const picked = view({ own: { tokS: 500 }, card: 'h200' });
    expect(picked).not.toHaveProperty('best');
    expect(picked.shown).toMatchObject({ card: { name: 'H200' }, cards: 1, obstacle: { why: 'speed' } });
  });
});

describe('why cards cannot do the work', () => {
  const l = usual('chat', 200, true);
  const obstacle = (card: CardAnswer, cards: number, load = l) => shownOf(card, cards, rater()(card, load), load, 'buy', 1.3).obstacle;

  it('the engine or the measurements lack it, or the model does not fit', () => {
    const h100 = cardOf('gpt-oss-120b', 'H100');
    expect(obstacle({ ...h100, ways: [], blocked: 'engine' }, 4)).toEqual({ why: 'engine' });
    expect(obstacle({ ...h100, ways: [], blocked: 'unmeasured' }, 4)).toEqual({ why: 'unmeasured' });
    // On no number of them.
    expect(obstacle(cardOf('glm-5', 'H100'), 8)).toEqual({ why: 'fit' });
    // Not on so few.
    expect(obstacle(cardOf('gpt-oss-120b', 'L40S'), 1)).toEqual({ why: 'fit', cards: 2 });
    expect(obstacle(cardOf('gpt-oss-120b', 'L40S'), 2)).toBeUndefined();
  });

  it('it fits, but one person alone would not get what was asked for', () => {
    const b200 = cardOf('gpt-oss-120b', 'B200');
    const other = { ...l, promptSpread: 0, answerSpread: 0 };
    expect(obstacle(b200, 1, { ...other, tokS: 500 })).toEqual({ why: 'speed' });
    expect(obstacle(b200, 1, { ...other, waitS: 0.001 })).toEqual({ why: 'wait' });
    expect(obstacle({ ...cardOf('qwen3.5-9b', 'RTX 3090'), id: 'x' }, 1, { ...other, prompt: 100_000, longest: 200_000 })).toEqual({ why: 'size' });
  });
});

describe('prices', () => {
  it('the visitor’s own take the place of the published ones', () => {
    const cards = priced({ prices: { buy: { h100: 25_000 }, rent: { h200: 3 } }, serverUsd: 0 }, answerOf('gpt-oss-120b').cards);
    const of = (name: string) => cards.find((c) => c.name === name)!;
    expect(of('H100')).toMatchObject({ priceUsd: 25_000, serverUsd: 0, rent: cardOf('gpt-oss-120b', 'H100').rent });
    expect(of('H200')).toMatchObject({ priceUsd: cardOf('gpt-oss-120b', 'H200').priceUsd, rent: { low: 3, usual: 3, clouds: 1 } });
    expect(priced(START, cards)[0]).toEqual(cards[0]);
  });

  it('a cheaper card is proposed once its price is known', () => {
    const cheap = view({ people: 3000, prices: { buy: { b200: 100 }, rent: {} }, serverUsd: 0 });
    expect(cheap.best!.card.name).toBe('B200');
    expect(cheap.shown!.buyUsd).toBe(800);
  });

  it('a card nobody rents out has no price by the month', () => {
    const { rent: _, ...h100 } = cardOf('gpt-oss-120b', 'H100');
    const v = viewOf(state({ card: 'h100' }), { ...answerOf('gpt-oss-120b'), cards: [h100] }, rate);
    expect(v.shown).not.toHaveProperty('rentUsd');
    expect(monthsToEven(v.shown!)).toBeUndefined();
    expect(growthOf(h100, rate(h100, v.load), v.load)[0]).not.toHaveProperty('rentUsd');
    expect(viewOf(state({ pay: 'rent' }), { ...answerOf('gpt-oss-120b'), cards: [h100] }, rate).best).toMatchObject({ card: { name: 'H100' } });
  });

  it('renting and buying cost the same after so many months', () => {
    expect(monthsToEven({ buyUsd: 26_200, rentUsd: 1817.7 })).toBeCloseTo(14.41, 2);
  });
});

describe('growthOf', () => {
  it('the fewest of the same card for more and more people, each count enough for certain', () => {
    const h200 = cardOf('gpt-oss-120b', 'H200');
    const l = usual('chat', 1000, true);
    const steps = growthOf(h200, rate(h200, l), l);
    expect(steps.map((g) => g.times)).toEqual([...TIMES]);
    expect(steps.map((g) => g.people)).toEqual([1000, 1500, 2000, 3000, 5000, 10_000]);
    for (const [i, g] of steps.entries()) {
      expect(g.cards!).toBeGreaterThanOrEqual(steps[i - 1]?.cards ?? 1);
      expect(g).toMatchObject({ buyUsd: costOf(h200, g.cards!, 'buy'), rentUsd: costOf(h200, g.cards! * MONTH, 'rent') });
    }
    const never = growthOf(h200, rate(h200, { ...l, tokS: 500 }), { ...l, tokS: 500 });
    expect(never[0]).toEqual({ times: 1, people: 1000 });
  });
});

describe('countOf', () => {
  it('enough for certain, else enough if the calculation is right, else none', () => {
    const of = (o: Partial<Option>) => countOf(o as Option);
    expect(of({ sure: { cards: 4 } as Option['sure'], likely: { cards: 2 } as Option['likely'] })).toBe(4);
    expect(of({ likely: { cards: 2 } as Option['likely'] })).toBe(2);
    expect(of({})).toBeUndefined();
  });

  it('a card that is enough only if the calculation is right comes after those that are for certain, and is shown as such', () => {
    // Words asked for so fast that few cards can.
    const v = view({ own: { tokS: 220 } });
    const only = v.options.filter((o) => !o.sure);
    expect(only.map((o) => o.likely !== undefined)).toEqual([true, true, true]);
    expect(v.options.slice(-3)).toEqual(only);
    expect(v.shown!.service!.verdict).toBe('sure');
    // So fast that none is for certain.
    const none = view({ own: { tokS: 280 } });
    expect(none.options.some((o) => o.sure)).toBe(false);
    expect(none.shown).toMatchObject({ cards: none.options[0]!.likely!.cards, service: { verdict: 'likely' } });
  });
});
