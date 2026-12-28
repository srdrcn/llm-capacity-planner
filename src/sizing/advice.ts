/**
 * From the ways to run a model on every card (src/web/model.ts) to what a person asks: which card, how many of them, what
 * they cost, whom they serve. The page runs it at every change; the only slow part, what one copy takes, depends
 * neither on the people nor on the number of cards and is kept.
 */
import type { CardAnswer, CardWay } from '../web/model';
import { arrivalRate, type Load } from './load';
import { badCase, bestUse, fewest, paced, rated, SLOWER, verdictOf, type Fleet, type Rated, type Verdict } from './size';
import { busy, type Busy } from './steady';

/** How the calculation is set to one's own machine: a step's time over the computed one, and what may still be missing. */
export interface Pace {
  pace: number;
  slower: number;
}
export const UNMEASURED: Pace = { pace: 1, slower: SLOWER };

/** The load as the model can take it: nothing longer than what it was made to read. */
export function fitted(l: Load, maxTokens = Number.POSITIVE_INFINITY): Load {
  const longest = Math.min(l.longest, maxTokens);
  const answer = Math.min(l.answer, longest / 2);
  return { ...l, longest, answer, thinking: Math.min(l.thinking, answer), prompt: Math.min(l.prompt, longest - answer) };
}

/** What one copy takes on each way of a card, worked out once for each kind of load. */
export function rater(pace: Pace = UNMEASURED): (card: CardAnswer, l: Load) => Rated[] {
  const kept = new Map<string, Rated[]>();
  return (card, l) => {
    const { people: _, perHour: __, ...kind } = l;
    const key = `${card.id} ${JSON.stringify(kind)}`;
    const known = kept.get(key);
    if (known) return known;
    const ways = card.ways.map((w) => rated(paced(w, pace.pace), l, pace.slower));
    kept.set(key, ways);
    return ways;
  };
}

/** What a card costs. `serverUsd`: a server without its cards, when the visitor says what that costs. */
export type Priced = Pick<CardAnswer, 'soldIn' | 'perServer' | 'memoryGB' | 'priceUsd' | 'rent'> & { serverUsd?: number };

/** Cards one has to buy to have `cards` of them. */
export const toBuy = (card: Pick<CardAnswer, 'soldIn'>, cards: number): number => Math.ceil(cards / card.soldIn) * card.soldIn;

/**
 * A server without its cards, dollars: the machine, and its own memory, which should be twice that of its cards. Nobody
 * publishes these prices as data; the rule is within 15 % of eight complete offers of 2026, from one card to eight of
 * the largest (docs/web.md).
 */
const MACHINE_USD = 8000;
const RAM_USD = 50;
const RAM_PER_CARD_GB = 2;

/** What one gets for buying `cards` cards. */
export interface Purchase {
  cards: number;
  servers: number;
  cardsUsd: number;
  serversUsd: number;
}

export function purchaseOf(card: Priced, cards: number): Purchase {
  const bought = toBuy(card, cards);
  const servers = Math.ceil(bought / card.perServer);
  const serversUsd = card.serverUsd === undefined ? servers * MACHINE_USD + bought * card.memoryGB * RAM_PER_CARD_GB * RAM_USD : servers * card.serverUsd;
  return { cards: bought, servers, cardsUsd: bought * card.priceUsd, serversUsd };
}

export type Pay = 'buy' | 'rent';

/** Dollars for `cards` cards: to buy them with their servers, or for an hour of them; undefined when nobody was found to rent them out. */
export function costOf(card: Priced, cards: number, pay: Pay): number | undefined {
  if (pay === 'rent') return card.rent && card.rent.usual * cards;
  const p = purchaseOf(card, cards);
  return p.cardsUsd + p.serversUsd;
}

/** The most cards a sum of money pays for. */
function affordable(card: Priced, usd: number, pay: Pay): number {
  if (pay === 'rent') return card.rent ? Math.floor(usd / card.rent.usual + 1e-9) : 0;
  // Another card always costs more, but not always the same: the first one of a server brings the server with it.
  let [least, most] = [0, Math.floor(usd / (card.priceUsd * card.soldIn) + 1e-9)];
  while (least < most) {
    const lots = Math.ceil((least + most) / 2);
    if ((costOf(card, lots * card.soldIn, 'buy') as number) <= usd) least = lots;
    else most = lots - 1;
  }
  return least * card.soldIn;
}

/** One card with the fewest of it that are enough. */
export interface Option {
  card: CardAnswer;
  /** Enough in the bad case too; undefined when no number of them is. */
  sure?: Fleet;
  /** Enough if the calculation is right. */
  likely?: Fleet;
  usd?: number;
}

/** A card the engine runs the model on by a slower or less tried way must be this much cheaper to come first. */
const LESS_TRIED = 1.25;

export function optionOf(card: CardAnswer, ways: readonly Rated[], l: Load, pay: Pay): Option {
  const [sure, likely] = [fewest(ways, card.perServer, l, true), fewest(ways, card.perServer, l, false)];
  const usd = sure && costOf(card, sure.cards, pay);
  return { card, ...(sure ? { sure } : {}), ...(likely ? { likely } : {}), ...(usd === undefined ? {} : { usd }) };
}

/** The cheapest first; those that are never enough for certain, or have no price, last. */
export function ranked(options: readonly Option[]): Option[] {
  const weight = (o: Option) => (o.usd === undefined ? Number.POSITIVE_INFINITY : o.usd * (o.card.partial ? LESS_TRIED : 1));
  const cards = (o: Option) => (o.sure ?? o.likely)?.cards ?? Number.POSITIVE_INFINITY;
  return [...options].sort((a, b) => {
    const [x, y] = [weight(a), weight(b)];
    return x === y ? cards(a) - cards(b) || 0 : x - y;
  });
}

/** The most people a sum of money serves: which card, and how many of it. */
export function forBudget(cards: readonly { card: CardAnswer; ways: readonly Rated[] }[], usd: number, l: Load, pay: Pay): { card: CardAnswer; fleet: Fleet; usd: number } | undefined {
  return cards
    .flatMap(({ card, ways }) => {
      const count = affordable(card, usd, pay);
      const fleet = count > 0 ? bestUse(ways, count, card.perServer, l) : undefined;
      return fleet ? [{ card, fleet, usd: costOf(card, fleet.cards, pay) as number }] : [];
    })
    .sort((a, b) => b.fleet.sure - a.fleet.sure || b.fleet.likely - a.fleet.likely || a.usd - b.usd)[0];
}

/** What people get from a number of cards. */
export interface Service {
  fleet: Fleet;
  verdict: Verdict;
  /** One copy at the busiest moments: as computed, and in the bad case. */
  usual: Busy;
  bad: Busy;
}

export function serviceOf(fleet: Fleet, l: Load, slower = SLOWER): Service {
  const each = arrivalRate(l) / fleet.copies;
  return { fleet, verdict: verdictOf(fleet, l.people), usual: busy(fleet.way, l, each), bad: busy(badCase(fleet.way), l, each, slower) };
}

/** A point of the curve of speed over people. */
export interface CurvePoint {
  people: number;
  /** Tokens a second of each person at the busiest moments, 0 when requests come faster than they are finished: as computed, and in the bad case. */
  tokS: number;
  badTokS: number;
}

/** How the speed falls as people come: from a few of them to somewhat more than the cards serve. */
export function curveOf(fleet: Fleet, l: Load, slower = SLOWER, points = 40): CurvePoint[] {
  const most = Math.max(fleet.likely * 1.25, l.people * 1.1, 10);
  // The people there are now have a point of their own: the page marks it.
  const at = new Set([l.people, ...Array.from({ length: points }, (_, i) => Math.max(1, Math.round((most * (i + 1)) / points)))]);
  return [...at].sort((x, y) => x - y).map((people) => {
    const each = arrivalRate({ ...l, people }) / fleet.copies;
    const [a, b] = [busy(fleet.way, l, each), busy(badCase(fleet.way), l, each, slower)];
    return { people, tokS: a.settles ? a.tokS : 0, badTokS: b.settles ? b.tokS : 0 };
  });
}

/** The way a card's cards are put to use. */
export const useOf = (ways: readonly Rated[], cards: number, card: Pick<CardAnswer, 'perServer'>, l: Load): Fleet | undefined => bestUse(ways, cards, card.perServer, l);

/** The way as the server described it, with what its memory holds. */
export const partsOf = (card: CardAnswer, fleet: Fleet): CardWay => card.ways.find((w) => w.tp === fleet.way.tp && w.small === fleet.way.small) as CardWay;
