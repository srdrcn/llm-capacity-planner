/**
 * A load test worked out instead of run: so many clients, each sending the next request when its answer is complete.
 * Published measurements are made this way, and so is the one a visitor can make on a card of their own; the time per
 * word is what both are compared in.
 */
import { randomFrom } from './load';
import { simulate, type Engine, type Request } from './simulate';

export interface Bench {
  prompt: number;
  answer: number;
  clients: number;
  /** Shortest length drawn, as a share of the two above; 1 when all requests are alike. */
  least?: number;
}

/** Requests worked out: several for each client, no more than settle the middle value. */
const REQUESTS = 600;

/** The value a share `q` of them stays under. */
export function quantile(values: readonly number[], q: number): number {
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.min(sorted.length - 1, Math.floor(q * sorted.length))] as number;
}

/** Milliseconds between two words of the middle request. */
export function wordMs(e: Engine, { prompt, answer, clients, least = 1 }: Bench): number {
  const random = randomFrom(1);
  const length = (tokens: number) => Math.max(2, Math.floor(tokens * (least + (1 - least) * random())));
  const count = Math.max(1, Math.round(clients));
  const requests: Request[] = Array.from({ length: Math.max(count, Math.min(6 * count, REQUESTS)) }, () => ({ prompt: length(prompt), cached: 0, answer: length(answer) }));
  const s = simulate(e, requests, count);
  return quantile(requests.map((q, i) => ((s.done[i] as number) - (s.first[i] as number)) / (q.answer - 1) / 1000), 0.5);
}
