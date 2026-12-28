/**
 * What people ask of the engine: how often, how long, how much of it the engine has seen before. `usual` holds what
 * published usage records and field reports say of each kind of work (docs/web.md has the sources); every number can be
 * replaced by one's own.
 */
import type { Request } from './simulate';

export const PURPOSES = ['chat', 'documents', 'code'] as const;
export type Purpose = (typeof PURPOSES)[number];

export interface Load {
  people: number;
  /** Requests of one person in the busiest hour of the day. */
  perHour: number;
  /** Mean tokens of a request, everything said before included, and the share of them the engine still has. */
  prompt: number;
  cached: number;
  /** Mean tokens of an answer, thinking included, and those of them that are thinking. */
  answer: number;
  thinking: number;
  /** Standard deviation of the lengths, over their mean. */
  promptSpread: number;
  answerSpread: number;
  /** Longest request allowed, answer included. */
  longest: number;
  /** Seconds between two requests of the same conversation. */
  gapS: number;
  /** Tokens a second each person is to get, and seconds until the first one, at the busiest moments. */
  tokS: number;
  waitS: number;
}

/** The busiest five minutes of the busiest hour, over its mean. */
export const BURST = 1.15;

/**
 * Coding agents: requests of one developer in the busiest hour, by the size of the team (small teams are the keen ones,
 * in a large company few run an agent at the same time). Between these the total only ever grows with the people.
 */
const AGENT_HOUR: [people: number, perHour: number][] = [
  [12, 180],
  [35, 90],
  [75, 50],
  [250, 30],
  [1000, 20],
];

function agentHour(people: number): number {
  const next = AGENT_HOUR.findIndex(([most]) => people <= most);
  if (next < 1) return (AGENT_HOUR.at(next) as [number, number])[1];
  const [[p, a], [q, b]] = [AGENT_HOUR[next - 1], AGENT_HOUR[next]] as [[number, number], [number, number]];
  return a * (b / a) ** (Math.log(people / p) / Math.log(q / p));
}

/** The usual load of a purpose, for a model that thinks before it answers or one that does not. */
export function usual(purpose: Purpose, people: number, thinks: boolean): Load {
  const spread = { promptSpread: 1, answerSpread: thinks ? 1.9 : 1 };
  if (purpose === 'chat')
    return { people, perHour: 2, prompt: 6000, cached: 0.4, answer: thinks ? 2000 : 450, thinking: thinks ? 1550 : 0, ...spread, longest: 40_000, gapS: 180, tokS: thinks ? 30 : 20, waitS: 5 };
  if (purpose === 'documents')
    return { people, perHour: 1, prompt: 16_000, cached: 0.4, answer: thinks ? 2300 : 800, thinking: thinks ? 1500 : 0, ...spread, longest: 64_000, gapS: 180, tokS: thinks ? 30 : 20, waitS: 10 };
  return { people, perHour: agentHour(people), prompt: 100_000, cached: 0.95, answer: 850, thinking: thinks ? 250 : 0, promptSpread: 0.5, answerSpread: 1.5, longest: 200_000, gapS: 30, tokS: 30, waitS: 10 };
}

/** Requests a second at the busiest moments, of everybody together. */
export const arrivalRate = (l: Pick<Load, 'people' | 'perHour'>): number => (l.people * l.perHour * BURST) / 3600;

/** A repeatable source of numbers between 0 and 1 (mulberry32). */
export function randomFrom(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), s | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Lengths spread as they are in usage records: many short ones, a few long ones (lognormal), none above `most`. */
export interface Lengths {
  /** Means of the length, of its square and of its cube. */
  moments: [number, number, number];
  draw(random: () => number): number;
}

/** Share of a normal distribution below `x` (Abramowitz and Stegun 26.2.17, right to seven digits). */
function below(x: number): number {
  const t = 1 / (1 + 0.2316419 * Math.abs(x));
  const tail = (Math.exp(-(x ** 2) / 2) / Math.sqrt(2 * Math.PI)) * t * (0.31938153 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))));
  return x > 0 ? 1 - tail : tail;
}

export function lengths(mean: number, spread: number, most: number): Lengths {
  const sigma = Math.sqrt(Math.log(1 + spread * spread));
  let mu = Math.log(mean) - sigma ** 2 / 2;
  const at = (k: number) => {
    const end = Math.log(most) - mu;
    return Math.exp(k * mu + (k * sigma) ** 2 / 2) * below(end / sigma - k * sigma) + most ** k * below(-end / sigma);
  };
  // Cutting the longest ones shortens the mean: what is left is stretched until it is right again.
  if (spread > 0) for (let i = 0; i < 20; i++) mu += Math.log(mean / at(1));
  return {
    moments: spread > 0 ? [mean, at(2), at(3)] : [mean, mean ** 2, mean ** 3],
    draw(random) {
      const normal = Math.sqrt(-2 * Math.log(1 - random())) * Math.cos(2 * Math.PI * random());
      return Math.max(1, Math.round(Math.min(most, Math.exp(mu + sigma * normal))));
    },
  };
}

/** How long prompts and answers are: neither leaves less room than the other needs on average. */
export const promptLengths = (l: Load): Lengths => lengths(l.prompt, l.promptSpread, Math.max(l.prompt * 1.2, l.longest - l.answer));
export const answerLengths = (l: Load): Lengths => lengths(l.answer, l.answerSpread, Math.max(l.answer * 1.2, l.longest - l.prompt));

/** Requests of `perSecond` arriving at random for `seconds`, and the moment each arrives (µs). */
export function drawn(l: Load, perSecond: number, seconds: number, random: () => number): { requests: Request[]; arrivals: number[] } {
  const [prompts, answers] = [promptLengths(l), answerLengths(l)];
  const requests: Request[] = [];
  const arrivals: number[] = [];
  for (let at = -Math.log(1 - random()) / perSecond; at < seconds; at -= Math.log(1 - random()) / perSecond) {
    const prompt = prompts.draw(random);
    arrivals.push(at * 1e6);
    requests.push({ prompt, cached: Math.floor(prompt * l.cached), answer: Math.max(2, answers.draw(random)) });
  }
  return { requests, arrivals };
}
