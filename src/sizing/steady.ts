/**
 * One copy of the engine in a steady stream of requests, in closed form: how many run at once, how fast each is
 * written, how long the first word takes. The same step times as simulate.ts, a hundred times faster, for searching
 * cards and people; test/sizing/steady.test.ts holds the two against each other.
 *
 * Every running request gets a word in each step, so they share the engine equally. For such a queue the odds of n
 * requests at once depend on the mean length alone, not on how lengths are spread: each n has odds of the arrival rate
 * over the rate at which n requests are finished, times the odds of n − 1 (a birth-death chain).
 */
import { answerLengths, promptLengths, type Load } from './load';
import { roomOf, type Engine } from './simulate';
import { stepUs } from './step';

/** The busiest moments are judged: one in twenty has more requests at once. */
const BUSY = 0.95;
/** One-sided 95 % of a normal distribution: how much the sizes of the conversations may add up above their mean. */
const SURE = 1.65;
/** Before the engine: the request read, its words cut into tokens; µs, and µs for each token of the prompt. */
const RECEIVE_US = 20_000;
const TOKENIZE_US = 4;

export interface Busy {
  /** False when requests arrive faster than they are finished: the queue only grows. */
  settles: boolean;
  /** Requests at once: on average, at the busiest moments, and as many as the memory (or the engine's own limit) holds. */
  mean: number;
  most: number;
  hold: number;
  /** Tokens a second of each person: at the busiest moments, on average, and alone. */
  tokS: number;
  usualTokS: number;
  aloneTokS: number;
  /** Seconds until the first word, on average. */
  firstS: number;
  /** Share of the prompts found in memory: less than hoped when conversations are pushed out before their next turn. */
  cached: number;
  /** Share of the time spent reading prompts. */
  reading: number;
}

interface Sizes {
  /** Tokens a running request holds on average (the longer it writes, the more often it is seen), and their deviation. */
  mean: number;
  sd: number;
  /** Mean square of the prompts' lengths over the square of their mean: looking back takes the square of the length. */
  uneven: number;
}

function sizesOf(l: Load): Sizes {
  const [prompt, answer] = [promptLengths(l).moments, answerLengths(l).moments];
  const written = answer[1] / (2 * answer[0]);
  return { mean: l.prompt + written, sd: Math.sqrt(prompt[1] - prompt[0] ** 2 + answer[2] / (3 * answer[0]) - written ** 2), uneven: prompt[1] / prompt[0] ** 2 };
}

/** Requests whose conversations fit in memory together, with room for a run of long ones; 0 when the longest does not fit. */
export function holds(e: Engine, l: Load, { mean, sd }: Pick<Sizes, 'mean' | 'sd'> = sizesOf(l)): number {
  if (roomOf(e.room, l.longest) > e.room.total) return 0;
  const each = roomOf(e.room, mean);
  const spare = (SURE * sd * (roomOf(e.room, mean * 1.01) - each)) / (mean * 0.01);
  const root = (Math.sqrt(spare ** 2 + 4 * each * e.room.total) - spare) / (2 * each);
  return Math.max(1, Math.min(e.requests, Math.floor(root ** 2)));
}

/** `perSecond`: requests a second for this copy. `slower`: the engine takes this many times as long as computed. */
export function busy(e: Engine, l: Load, perSecond: number, slower = 1): Busy {
  const sizes = sizesOf(l);
  const hold = holds(e, l, sizes);
  const context = sizes.mean;
  const word = (n: number) => stepUs(e.cost, { writing: n, context });
  const arrive = (perSecond * slower) / 1e6;
  const aloneTokS = 1e6 / (word(1) * slower);
  const none: Busy = { settles: false, mean: 0, most: 0, hold, tokS: 0, usualTokS: 0, aloneTokS, firstS: Number.POSITIVE_INFINITY, cached: l.cached, reading: 1 };
  if (hold < 1) return none;

  const at = (cached: number): Busy => {
    const fresh = Math.max(1, l.prompt * (1 - cached));
    /** What reading one prompt adds to the steps while n others write. */
    const read = (n: number) => {
      const slice = Math.max(1, e.stepTokens - n);
      const load = { writing: n, context, reading: Math.min(fresh, slice), before: Math.min(fresh, slice) * (l.prompt - fresh / 2) * sizes.uneven };
      return Math.max(1, fresh / slice) * (stepUs(e.cost, load) - (n > 0 ? stepUs(e.cost, { writing: n, context }) : 0));
    };
    const odds: number[] = [0];
    let top = 0;
    let rate = 0;
    for (let n = 1; n <= hold; n++) {
      rate = n / (l.answer * word(n) + n * read(n));
      const next = (odds[n - 1] as number) + Math.log(arrive / rate);
      odds.push(next);
      top = Math.max(top, next);
      // The rest is too unlikely to matter.
      if (next < top - 20 && arrive < rate) break;
    }
    const full = odds.length > hold;
    const over = arrive / rate;
    if (full && over >= 1) return none;
    const p = odds.map((x) => Math.exp(x - top));
    // Beyond what the memory holds, requests wait: a geometric tail.
    const last = p.at(-1) as number;
    const waiting = full ? (last * over) / (1 - over) : 0;
    const all = p.reduce((a, x) => a + x, 0) + waiting;
    let sum = 0;
    let most = 0;
    for (let n = 0; n < p.length && sum < BUSY * all; n++) {
      sum += p[n] as number;
      most = n;
    }
    if (sum < BUSY * all) most = hold + Math.ceil(Math.log(((1 - BUSY) * all) / waiting) / Math.log(over));
    const queued = full ? waiting / (1 - over) : 0;
    const mean = (p.reduce((a, x, n) => a + n * x, 0) + hold * waiting + queued) / all;
    const speed = (n: number) => 1e6 / (slower * (word(n) + ((n - 1) * read(n)) / l.answer));
    const typical = Math.max(1, Math.round(Math.min(mean, hold)));
    const own = read(typical);
    const reading = Math.min(0.99, arrive * own);
    const turn = (reading * own * sizes.uneven) / (2 * (1 - reading));
    const place = full ? (waiting / all) * (1 / (1 - over) / rate) : 0;
    const usual = mean / Math.max(1e-9, 1 - (p[0] as number) / all);
    return {
      settles: true,
      mean,
      most: Math.max(1, most),
      hold,
      tokS: speed(Math.max(1, Math.min(hold, most))),
      usualTokS: speed(Math.max(1, Math.min(hold, usual))),
      aloneTokS,
      firstS: (RECEIVE_US + TOKENIZE_US * l.prompt + slower * (word(typical) / 2 + own + turn + place)) / 1e6,
      cached,
      reading,
    };
  };

  // A finished conversation stays in memory until others need the room: its next turn finds it when it comes in time.
  let cached = l.cached;
  let found = at(cached);
  const kept = roomOf(e.room, l.prompt + l.answer);
  for (let turn = 0; turn < 8 && l.cached > 0; turn++) {
    const free = Math.max(0, e.room.total - Math.min(found.settles ? found.mean : hold, hold) * roomOf(e.room, context));
    const next = l.cached * (1 - Math.exp(-free / (kept * perSecond * l.gapS)));
    if (Math.abs(next - cached) < 0.01) break;
    cached = next;
    found = at(cached);
  }
  return found;
}
