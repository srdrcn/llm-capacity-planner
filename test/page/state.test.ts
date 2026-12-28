import fc from 'fast-check';
import { describe, expect, it } from 'vitest';
import { addressOf, cardKey, loadOf, MODES, MOST_CARDS, MOST_PEOPLE, OWN_KEYS, ownWithin, paceOf, priceWithin, START, stateOf, within, type State } from '../../src/page/state';
import { UNMEASURED } from '../../src/sizing/advice';
import { PURPOSES, usual } from '../../src/sizing/load';

const state = (over: Partial<State> = {}): State => ({ ...START, ...over });

describe('the address', () => {
  it('says in Turkish words what differs from the start', () => {
    expect(addressOf(START)).toBe('is=sohbet&kisi=200');
    expect(addressOf(state({ model: 'Qwen/Qwen3-32B', purpose: 'code', people: 40, mode: 'own', card: 'l40s@8.9', cards: 4, pay: 'rent', thinks: false, own: { prompt: 9000, tokS: 25 }, pace: 1.2, serverUsd: 0 }))).toBe(
      'model=Qwen/Qwen3-32B&is=kod&kisi=40&secim=kartim&kart=l40s&adet=4&odeme=kirala&dusunme=0&soru=9000&hiz=25&kat=1.2&sunucu=0',
    );
    expect(addressOf(state({ purpose: 'documents', mode: 'budget', usd: 80_000, thinks: true, prices: { buy: { l40s: 9000, h100: 25_000 }, rent: { h100: 2.5 } } }))).toBe('is=belge&kisi=200&secim=butce&butce=80000&dusunme=1&fiyat=l40s:9000,h100:25000&kira=h100:2.5');
  });

  it('shows the same answer when it is opened again', () => {
    const prices = fc.dictionary(fc.stringMatching(/^[a-z][a-z0-9-]{0,15}$/), fc.integer({ min: 1, max: 9_999_999 }), { maxKeys: 4, noNullPrototype: true });
    const any = fc.record<State>(
      {
        model: fc.stringMatching(/^[\w.-]{1,30}\/[\w.-]{1,30}$/),
        purpose: fc.constantFrom(...PURPOSES),
        people: fc.integer({ min: 1, max: MOST_PEOPLE }),
        mode: fc.constantFrom(...MODES),
        card: fc.stringMatching(/^[a-z][a-z0-9-]{0,30}$/),
        cards: fc.integer({ min: 1, max: MOST_CARDS }),
        usd: fc.integer({ min: 1, max: 1e9 }),
        pay: fc.constantFrom('buy' as const, 'rent' as const),
        thinks: fc.boolean(),
        own: fc.record({ perHour: fc.integer({ min: 1, max: 3600 }), cached: fc.constantFrom(0, 0.5, 0.99), longest: fc.integer({ min: 1000, max: 4_000_000 }) }, { requiredKeys: [] }),
        pace: fc.constantFrom(0.2, 0.75, 5),
        prices: fc.record({ buy: prices, rent: fc.constant({}) }),
        serverUsd: fc.integer({ min: 0, max: 9_999_999 }),
      },
      { requiredKeys: ['purpose', 'people', 'mode', 'usd', 'pay', 'own', 'prices'] },
    );
    fc.assert(
      fc.property(any, (s) => {
        // A sum of money is only said when it is asked about.
        expect(stateOf(`#${addressOf(s)}`)).toEqual({ ...s, usd: s.mode === 'budget' ? s.usd : START.usd });
      }),
    );
  });

  it('what it does not say, or says wrongly, is as at the start; numbers stay within reason', () => {
    expect(stateOf('')).toEqual(START);
    expect(stateOf('#is=hack&kisi=çok&secim=&adet=-&butce=x&odeme=1&dusunme=evet&kat=&fiyat=a,b:,:5,l40s:1.2.3&sunucu=yok&model=&kart= &soru=')).toEqual(START);
    expect(stateOf('kisi=0&adet=0&hiz=9999999&tekrar=2&sunucu=-5&kat=100')).toMatchObject({ people: 1, cards: 1, own: { tokS: 500, cached: 0.99 }, serverUsd: 0, pace: 5 });
    expect(stateOf('kisi=12.4&adet=2.6')).toMatchObject({ people: 12, cards: 3 });
    expect(stateOf(`model=${'a'.repeat(500)}`).model).toHaveLength(200);
    expect(stateOf('fiyat=l40s:9000, h100:0,x y:5&kira=h100:0.0001').prices).toEqual({ buy: { l40s: 9000, h100: 1 }, rent: { h100: 0.001 } });
  });
});

describe('numbers typed in', () => {
  it('are brought within reason; anything else is no number', () => {
    expect([within('5', 1, 3), within('-5', 1, 3), within('2', 1, 3)]).toEqual([3, 1, 2]);
    for (const none of ['', '  ', 'üç', undefined, Number.NaN]) expect(within(none, 1, 3)).toBeUndefined();
    expect(ownWithin('cached', '1')).toBe(0.99);
    expect(ownWithin('answer', 0)).toBe(2);
    expect([priceWithin('server', 0), priceWithin('buy', 0), priceWithin('rent', 1e9)]).toEqual([0, 1, 10_000]);
  });

  it('a card is known by its name without the end of its id', () => {
    expect([cardKey('l40s@8.9'), cardKey('rtx-pro-6000')]).toEqual(['l40s', 'rtx-pro-6000']);
  });
});

describe('loadOf', () => {
  it('is the usual one of the purpose, thinking as the model does unless told', () => {
    expect(loadOf(START, { thinks: true })).toEqual(usual('chat', 200, true));
    expect(loadOf(START, { thinks: false })).toEqual(usual('chat', 200, false));
    expect(loadOf(state({ thinks: false }), { thinks: true })).toEqual(usual('chat', 200, false));
  });

  it('takes the visitor’s own numbers: a longer answer has its share of thinking, longer requests are let in', () => {
    const l = loadOf(state({ own: { answer: 4000, prompt: 50_000 } }), { thinks: true });
    expect(l).toMatchObject({ answer: 4000, thinking: 3100, prompt: 50_000, longest: 81_000 });
    expect(loadOf(state({ own: { prompt: 50_000, longest: 60_000 } }), { thinks: true }).longest).toBe(60_000);
    for (const key of OWN_KEYS) expect(loadOf(state({ own: { [key]: 1 } }), { thinks: true })[key]).toBe(1);
  });

  it('is never longer than what the model reads', () => {
    expect(loadOf(state({ purpose: 'code' }), { thinks: true, maxTokens: 32_768 })).toMatchObject({ longest: 32_768, answer: 850, prompt: 31_918 });
  });
});

describe('paceOf', () => {
  it('leaves less open once the visitor measured', () => {
    expect(paceOf({})).toEqual(UNMEASURED);
    expect(paceOf({ pace: 1.4 })).toEqual({ pace: 1.4, slower: 1.1 });
  });
});
