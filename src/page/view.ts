/** From what the visitor chose to what the page shows: the proposed cards, the card looked at, and what so many of it do. */
import { costOf, forBudget, optionOf, purchaseOf, ranked, serviceOf, useOf, type Option, type Pay, type Priced, type Purchase, type Service } from '../sizing/advice';
import { fewest, type Limit, type Rated } from '../sizing/size';
import type { Load } from '../sizing/load';
import type { CardAnswer, ModelAnswer } from '../web/model';
import { cardKey, loadOf, MOST_CARDS, paceOf, type State } from './state';

/** Hours of a month, for what is rented by the hour. */
export const MONTH = 730;

export type Rate = (card: CardAnswer, l: Load) => Rated[];

/** Why so many cards of a kind cannot do the work at all. */
export type Obstacle =
  /** The engine does not run the model there, or no card of its generation was measured. */
  | { why: 'engine' | 'unmeasured' }
  /** The model needs at least so many of them; undefined when no number is enough. */
  | { why: 'fit'; cards?: number }
  /** It fits, but one person alone would not get what was asked for. */
  | { why: Limit };

/** So many cards of one kind, and what they do. */
export interface Shown {
  card: CardAnswer;
  cards: number;
  /** What is enough of this card. */
  option: Option;
  service?: Service;
  obstacle?: Obstacle;
  /** Dollars: to buy them with their servers, and to rent them for a month. */
  purchase: Purchase;
  buyUsd: number;
  rentUsd?: number;
  /** Fewer of the same card, enough if people take their words more slowly than asked for. */
  slowly?: { tokS: number; cards: number; buyUsd: number; rentUsd?: number };
}

export interface View {
  /** Every card, at the visitor's own prices where there are any. */
  cards: CardAnswer[];
  load: Load;
  slower: number;
  /** The proposed cards, best first. */
  options: Option[];
  /** What is shown when nothing is picked: undefined when no card can do the work. */
  best?: { card: CardAnswer; cards: number };
  shown?: Shown;
}

/** The number of an option's cards to begin with: enough for certain, else enough if the calculation is right. */
export const countOf = (o: Option): number | undefined => (o.sure ?? o.likely)?.cards;

function obstacleOf(card: CardAnswer, ways: readonly Rated[], cards: number): Obstacle {
  if (card.blocked === 'engine' || card.blocked === 'unmeasured') return { why: card.blocked };
  const least = Math.min(...ways.map((r) => r.way.tp));
  if (ways.length === 0) return { why: 'fit' };
  if (least > cards) return { why: 'fit', cards: least };
  const fits = ways.filter((r) => r.way.tp <= cards);
  return { why: (fits.at(-1) as Rated).likely.limit };
}

export function shownOf(card: CardAnswer, cards: number, ways: readonly Rated[], l: Load, pay: Pay, slower: number): Shown {
  const fleet = useOf(ways, cards, card, l);
  const rentUsd = costOf(card, cards * MONTH, 'rent');
  return {
    card,
    cards,
    option: optionOf(card, ways, l, pay),
    ...(fleet ? { service: serviceOf(fleet, l, slower) } : { obstacle: obstacleOf(card, ways, cards) }),
    purchase: purchaseOf(card, cards),
    buyUsd: costOf(card, cards, 'buy') as number,
    ...(rentUsd === undefined ? {} : { rentUsd }),
  };
}

/** The speed that is asked about beside the wanted one, as a share of it. */
const SLOWLY = 2 / 3;

/** What would be enough at that speed, when it saves cards. */
function slowlyOf({ card, cards }: Shown, rate: Rate, l: Load): Shown['slowly'] {
  const calm = { ...l, tokS: l.tokS * SLOWLY };
  const fleet = fewest(rate(card, calm), card.perServer, calm, true);
  const enough = fleet && purchaseOf(card, fleet.cards).cards;
  if (enough === undefined || enough >= cards) return undefined;
  const rentUsd = costOf(card, enough * MONTH, 'rent');
  return { tokS: calm.tokS, cards: enough, buyUsd: costOf(card, enough, 'buy') as number, ...(rentUsd === undefined ? {} : { rentUsd }) };
}

/** The cards of an answer at the visitor's own prices. */
export function priced(s: Pick<State, 'prices' | 'serverUsd'>, all: readonly CardAnswer[]): (CardAnswer & Priced)[] {
  return all.map((c) => {
    const [buy, rent] = [s.prices.buy[cardKey(c.id)], s.prices.rent[cardKey(c.id)]];
    return { ...c, ...(buy === undefined ? {} : { priceUsd: buy }), ...(rent === undefined ? {} : { rent: { low: rent, usual: rent, clouds: 1 } }), ...(s.serverUsd === undefined ? {} : { serverUsd: s.serverUsd }) };
  });
}

export function viewOf(s: State, a: ModelAnswer, rate: Rate): View {
  const load = loadOf(s, a.model);
  const { slower } = paceOf(s);
  const cards = priced(s, a.cards);
  const proposed = cards.filter((c) => c.proposed).map((card) => ({ card, ways: rate(card, load) }));
  const options = ranked(proposed.map(({ card, ways }) => optionOf(card, ways, load, s.pay)));
  let best = options.flatMap((o) => (countOf(o) === undefined ? [] : [{ card: o.card, cards: countOf(o) as number }]))[0];
  if (s.mode === 'budget') {
    const f = forBudget(proposed, s.pay === 'rent' ? s.usd / MONTH : s.usd, load, s.pay);
    best = f && { card: f.card, cards: f.fleet.cards };
  }
  // A link may name a card without the end of its id.
  const card = (s.card && (cards.find((c) => c.id === s.card) ?? cards.find((c) => cardKey(c.id) === s.card))) || best?.card;
  if (!card) return { cards, load, slower, options };
  const ways = rate(card, load);
  const usual = s.mode === 'own' ? 1 : card.id === best?.card.id ? best.cards : (countOf(optionOf(card, ways, load, s.pay)) ?? 1);
  const count = Math.min(MOST_CARDS, s.cards ?? usual);
  const shown = shownOf(card, count, ways, load, s.pay, slower);
  const slowly = s.mode === 'advise' && s.cards === undefined ? slowlyOf(shown, rate, load) : undefined;
  return { cards, load, slower, options, ...(best ? { best } : {}), shown: { ...shown, ...(slowly ? { slowly } : {}) } };
}

/** A step of the growth table: `times` as many people, and the fewest of the same card that serve them. */
export interface Growth {
  times: number;
  people: number;
  cards?: number;
  buyUsd?: number;
  rentUsd?: number;
}

export const TIMES = [1, 1.5, 2, 3, 5, 10] as const;

export function growthOf(card: CardAnswer, ways: readonly Rated[], l: Load): Growth[] {
  return TIMES.map((times) => {
    const people = Math.round(l.people * times);
    const fleet = fewest(ways, card.perServer, { ...l, people }, true);
    if (!fleet) return { times, people };
    const rentUsd = costOf(card, fleet.cards * MONTH, 'rent');
    return { times, people, cards: fleet.cards, buyUsd: costOf(card, fleet.cards, 'buy') as number, ...(rentUsd === undefined ? {} : { rentUsd }) };
  });
}

/** Months after which renting has cost more than buying; undefined for a card nobody was found to rent out. */
export const monthsToEven = (s: Pick<Shown, 'buyUsd' | 'rentUsd'>): number | undefined => s.rentUsd && s.buyUsd / s.rentUsd;
