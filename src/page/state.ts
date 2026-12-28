/**
 * What the visitor chose. It is kept in the address after the '#', in Turkish words, so that a link shows the same
 * answer and nothing of it reaches the server.
 */
import { fitted, UNMEASURED, type Pace, type Pay } from '../sizing/advice';
import { usual, type Load, type Purpose } from '../sizing/load';
import type { ModelInfo } from '../web/model';

/** Propose a card, use the ones I have, or see what a sum of money buys. */
export const MODES = ['advise', 'own', 'budget'] as const;
export type Mode = (typeof MODES)[number];

/** The assumptions a visitor can replace: name in the address, least and most taken. */
const OWN = {
  perHour: ['istek', 0.01, 3600],
  prompt: ['soru', 1, 2_000_000],
  cached: ['tekrar', 0, 0.99],
  answer: ['cevap', 2, 200_000],
  longest: ['uzun', 1000, 4_000_000],
  tokS: ['hiz', 1, 500],
  promptSpread: ['sorudagilim', 0, 5],
  answerSpread: ['cevapdagilim', 0, 5],
} as const satisfies Partial<Record<keyof Load, readonly [string, number, number]>>;
export type OwnKey = keyof typeof OWN;
export const OWN_KEYS = Object.keys(OWN) as OwnKey[];

export interface State {
  /** The model asked for; undefined until the visitor or the page picks one. */
  model?: string;
  purpose: Purpose;
  people: number;
  mode: Mode;
  /** The card and the number of them looked at, when they are not the proposed ones. */
  card?: string;
  cards?: number;
  /** Dollars to spend: once to buy, or each month to rent. */
  usd: number;
  pay: Pay;
  /** Whether the model thinks before it answers, when that is not left to the model. */
  thinks?: boolean;
  own: Partial<Record<OwnKey, number>>;
  /** A step's time over the computed one, measured on the visitor's own card. */
  pace?: number;
  /** Prices the visitor was quoted, dollars, by card (`cardKey`): to buy one, and to rent one for an hour. */
  prices: Record<Pay, Record<string, number>>;
  /** What a server costs without its cards: 0 for those who have one. */
  serverUsd?: number;
}

/** A card in an address: its id without the compute capability at the end ("l40s" of "l40s@8.9"). */
export const cardKey = (id: string): string => id.split('@')[0] as string;

export const START: State = { purpose: 'chat', people: 200, mode: 'advise', usd: 50_000, pay: 'buy', own: {}, prices: { buy: {}, rent: {} } };

export const MOST_PEOPLE = 1_000_000;
export const MOST_CARDS = 10_000;
const PACE = [0.2, 5] as const;

const PURPOSE_WORD: Record<Purpose, string> = { chat: 'sohbet', documents: 'belge', code: 'kod' };
const MODE_WORD: Record<Mode, string> = { advise: 'oner', own: 'kartim', budget: 'butce' };
const PAY_WORD: Record<Pay, string> = { buy: 'al', rent: 'kirala' };
const PRICE_WORD: Record<Pay, string> = { buy: 'fiyat', rent: 'kira' };
/** Least and most taken, dollars. */
const PRICE = { buy: [1, 1e7], rent: [0.001, 10_000], server: [0, 1e7] } as const;
export const priceWithin = (of: keyof typeof PRICE, value: unknown): number | undefined => within(value, PRICE[of][0], PRICE[of][1]);

/** A number between two others, or undefined for anything else. */
export function within(value: unknown, least: number, most: number): number | undefined {
  const v = typeof value === 'string' && value.trim() === '' ? Number.NaN : Number(value);
  return Number.isFinite(v) ? Math.min(most, Math.max(least, v)) : undefined;
}

export const ownWithin = (key: OwnKey, value: unknown): number | undefined => within(value, OWN[key][1], OWN[key][2]);

/** The address of a state: only what differs from the start. */
export function addressOf(s: State): string {
  const q = new URLSearchParams();
  if (s.model) q.set('model', s.model);
  q.set('is', PURPOSE_WORD[s.purpose]);
  q.set('kisi', String(s.people));
  if (s.mode !== START.mode) q.set('secim', MODE_WORD[s.mode]);
  if (s.card) q.set('kart', cardKey(s.card));
  if (s.cards) q.set('adet', String(s.cards));
  if (s.mode === 'budget') q.set('butce', String(s.usd));
  if (s.pay !== START.pay) q.set('odeme', PAY_WORD[s.pay]);
  if (s.thinks !== undefined) q.set('dusunme', s.thinks ? '1' : '0');
  for (const key of OWN_KEYS) if (s.own[key] !== undefined) q.set(OWN[key][0], String(s.own[key]));
  if (s.pace) q.set('kat', String(s.pace));
  for (const pay of ['buy', 'rent'] as const) {
    const prices = Object.entries(s.prices[pay]);
    if (prices.length) q.set(PRICE_WORD[pay], prices.map(([card, usd]) => `${card}:${usd}`).join(','));
  }
  if (s.serverUsd !== undefined) q.set('sunucu', String(s.serverUsd));
  // Names stay readable: these are allowed after the '#'.
  return q.toString().replaceAll('%2F', '/').replaceAll('%3A', ':').replaceAll('%2C', ',');
}

/** "l40s:9000,h100:25000" as prices by card. */
function pricesOf(text: string | null, pay: Pay): Record<string, number> {
  return Object.fromEntries(
    (text ?? '').split(',').flatMap((part) => {
      const [, card, value] = /^([\w-]{1,80}):([\d.]+)$/.exec(part.trim()) ?? [];
      const usd = priceWithin(pay, value ?? '');
      return card && usd !== undefined ? [[card, usd]] : [];
    }),
  );
}

const keyOf = <K extends string>(words: Record<K, string>, word: string | null): K | undefined => (Object.keys(words) as K[]).find((k) => words[k] === word);

/** The state an address describes; what it does not say, or says wrongly, is as at the start. */
export function stateOf(address: string): State {
  const q = new URLSearchParams(address.replace(/^#/, ''));
  const number = (name: string, least: number, most: number) => within(q.get(name) ?? '', least, most);
  const own: State['own'] = {};
  for (const key of OWN_KEYS) {
    const [name, least, most] = OWN[key];
    const v = number(name, least, most);
    if (v !== undefined) own[key] = v;
  }
  const [model, card] = [q.get('model')?.trim().slice(0, 200), q.get('kart')?.trim().slice(0, 80)];
  const cards = number('adet', 1, MOST_CARDS);
  const pace = number('kat', ...PACE);
  const thinks = q.get('dusunme');
  const serverUsd = number('sunucu', ...PRICE.server);
  return {
    ...(model ? { model } : {}),
    purpose: keyOf(PURPOSE_WORD, q.get('is')) ?? START.purpose,
    people: Math.round(number('kisi', 1, MOST_PEOPLE) ?? START.people),
    mode: keyOf(MODE_WORD, q.get('secim')) ?? START.mode,
    ...(card ? { card } : {}),
    ...(cards ? { cards: Math.round(cards) } : {}),
    usd: number('butce', 1, 1e9) ?? START.usd,
    pay: keyOf(PAY_WORD, q.get('odeme')) ?? START.pay,
    ...(thinks === '1' || thinks === '0' ? { thinks: thinks === '1' } : {}),
    own,
    ...(pace ? { pace } : {}),
    prices: { buy: pricesOf(q.get(PRICE_WORD.buy), 'buy'), rent: pricesOf(q.get(PRICE_WORD.rent), 'rent') },
    ...(serverUsd === undefined ? {} : { serverUsd }),
  };
}

/** The load of a state on a model: the usual one of its purpose, with the visitor's own numbers in place of the usual ones. */
export function loadOf(s: State, m: Pick<ModelInfo, 'thinks' | 'maxTokens'>): Load {
  const base = usual(s.purpose, s.people, s.thinks ?? m.thinks);
  const l = { ...base, ...s.own };
  // An answer of another length keeps its share of thinking, and longer requests are allowed when the usual one is long.
  l.thinking = (base.thinking * l.answer) / base.answer;
  if (s.own.longest === undefined) l.longest = Math.max(l.longest, 1.5 * (l.prompt + l.answer));
  return fitted(l, m.maxTokens);
}

/** With a measurement of one's own little is left to chance. */
const MEASURED_SLOWER = 1.1;
export const paceOf = (s: Pick<State, 'pace'>): Pace => (s.pace ? { pace: s.pace, slower: MEASURED_SLOWER } : UNMEASURED);
