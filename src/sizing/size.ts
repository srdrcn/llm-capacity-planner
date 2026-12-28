/**
 * How many cards for how many people, and the other way round. A copy of the model on a card (or split over a few) can
 * take a certain number of requests a second before its people wait too long or get their words too slowly; copies and
 * cards follow by division. Each is worked out twice: as computed, and with the engine slower and the memory smaller
 * than computed, so that the answer can say how sure it is.
 */
import { CACHE_BYTES, type CacheFormat } from '../model/vllm-kv';
import { arrivalRate, BURST, type Load } from './load';
import type { Engine } from './simulate';
import { busy } from './steady';

/** One way to run the model: a copy of it on `tp` cards. */
export interface Way extends Engine {
  tp: number;
  /** Room for conversations when all that is uncertain goes against it. */
  least: number;
  /** How conversations are stored. */
  cache: CacheFormat;
}

/**
 * How much longer than computed a step may take. Of the measured runs of current engines the calculation had never seen,
 * four out of five (Vultr's) and nineteen out of twenty (InferenceX's) stayed below it (docs/web.md).
 */
export const SLOWER = 1.3;

/** What stops a copy from taking more: the longest request does not fit, conversations fill the memory, words come too slowly, or the first one too late. */
export type Limit = 'size' | 'memory' | 'speed' | 'wait';

export interface Capacity {
  /** Requests a second one copy takes; 0 when it cannot do the work at all. */
  perSecond: number;
  limit: Limit;
}

/** The engine as it is in the bad case. */
export const badCase = (w: Way): Way => ({ ...w, room: { ...w.room, total: Math.min(w.least, w.room.total) } });

/** The engine as someone measured it: every step takes `pace` times as long as computed. */
export function paced(w: Way, pace: number): Way {
  const by = <T extends number[]>(v: T) => v.map((x) => x * pace) as T;
  const { cost: c } = w;
  return {
    ...w,
    cost: {
      ...c,
      fixed: c.fixed * pace,
      token: c.token * pace,
      ...(c.experts ? { experts: { ...c.experts, all: c.experts.all * pace } } : {}),
      write: by(c.write),
      read: by(c.read),
      look: c.look.map((l) => ({ ...l, write: l.write * pace, read: l.read * pace })),
      word: by(c.word),
    },
  };
}

/** Rates tried: from the most an engine could finish down to a ten-thousandth of it. */
const LEAST_SHARE = 1e-4;
const HALVINGS = 12;

export function capacity(w: Way, l: Load, slower = 1): Capacity {
  const fault = (perSecond: number): Limit | undefined => {
    const b = busy(w, l, perSecond, slower);
    if (b.hold === 0) return 'size';
    if (b.settles && b.most <= b.hold) return b.tokS < l.tokS ? 'speed' : b.firstS > l.waitS ? 'wait' : undefined;
    return 'memory';
  };
  const { hold, aloneTokS } = busy(w, l, LEAST_SHARE, slower);
  const most = (Math.max(1, hold) * aloneTokS) / l.answer;
  let [good, bad] = [most * LEAST_SHARE, most];
  let limit = fault(good);
  if (limit) return { perSecond: 0, limit };
  limit = fault(bad) as Limit;
  for (let i = 0; i < HALVINGS; i++) {
    const middle = Math.sqrt(good * bad);
    const f = fault(middle);
    if (f) [bad, limit] = [middle, f];
    else good = middle;
  }
  return { perSecond: good, limit };
}

/** A way with what one copy takes: as computed, and in the bad case. */
export interface Rated {
  way: Way;
  likely: Capacity;
  sure: Capacity;
}

/** `slower`: how much longer than computed a step takes in the bad case. */
export const rated = (way: Way, l: Load, slower = SLOWER): Rated => ({ way, likely: capacity(way, l), sure: capacity(badCase(way), l, slower) });

/** A number of cards at work. */
export interface Fleet {
  way: Way;
  copies: number;
  cards: number;
  servers: number;
  /** People it serves: in the bad case, and as computed. */
  sure: number;
  likely: number;
  /** What stops it from serving more. */
  limit: Limit;
}

/** People `copies` copies serve, each taking `perSecond` requests a second. */
const peopleOf = (copies: number, perSecond: number, l: Load) => Math.floor((copies * perSecond * 3600) / (l.perHour * BURST) + 1e-9);

function fleetOf(r: Rated, copies: number, l: Load, perServer: number): Fleet {
  const { tp } = r.way;
  return { way: r.way, copies, cards: copies * tp, servers: Math.ceil(copies / Math.floor(perServer / tp)), sure: peopleOf(copies, r.sure.perSecond, l), likely: peopleOf(copies, r.likely.perSecond, l), limit: r.likely.limit };
}

/** The first is the better use of the same cards: more people for certain, then more people, then the engine's own settings, then fewer cards for a copy. */
const better = (a: Fleet, b: Fleet) => b.sure - a.sure || b.likely - a.likely || CACHE_BYTES[b.way.cache] - CACHE_BYTES[a.way.cache] || a.way.tp - b.way.tp;

/** What `cards` cards do at best, `perServer` of them in a server; undefined when the model does not fit on them. */
export function bestUse(ways: readonly Rated[], cards: number, perServer: number, l: Load): Fleet | undefined {
  return ways
    .filter((r) => r.way.tp <= Math.min(cards, perServer) && r.likely.perSecond > 0)
    .map((r) => fleetOf(r, Math.floor(cards / perServer) * Math.floor(perServer / r.way.tp) + Math.floor((cards % perServer) / r.way.tp), l, perServer))
    .sort(better)[0];
}

/** The fewest cards that serve everybody: in the bad case too (`sure`), or as computed. */
export function fewest(ways: readonly Rated[], perServer: number, l: Load, sure: boolean): Fleet | undefined {
  const need = arrivalRate(l);
  return ways
    .flatMap((r) => {
      const { perSecond } = sure ? r.sure : r.likely;
      return perSecond > 0 && r.way.tp <= perServer ? [fleetOf(r, Math.max(1, Math.ceil(need / perSecond - 1e-9)), l, perServer)] : [];
    })
    .sort((a, b) => a.cards - b.cards || better(a, b))[0];
}

/** Whether a fleet is enough: in the bad case too, only if the calculation is right, or not at all. */
export type Verdict = 'sure' | 'likely' | 'short';
export const verdictOf = (f: Pick<Fleet, 'sure' | 'likely'>, people: number): Verdict => (f.sure >= people ? 'sure' : f.likely >= people ? 'likely' : 'short');
