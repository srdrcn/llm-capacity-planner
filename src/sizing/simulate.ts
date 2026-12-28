/**
 * One copy of the engine at work, request by request: vLLM's scheduler (every running request gets a word in each step,
 * prompts are read in the room left, a new request starts when the memory for its conversation is free) with the step
 * times of step.ts. Steps in which nothing arrives, ends or is read are passed together, so that an hour of work takes
 * a few milliseconds and the page can run it at every change.
 */
import { stepUs, type StepCost } from './step';

export interface Request {
  /** Tokens of the prompt, and those of them the engine still has from earlier. */
  prompt: number;
  cached: number;
  answer: number;
}

/** The memory for conversations: what one of `tokens` takes, against the room. Any unit. */
export interface Room {
  total: number;
  fixed: number;
  /** Per token, `window` of them at most (null: all). */
  groups: { window: number | null; perToken: number }[];
}

export interface Engine {
  cost: StepCost;
  room: Room;
  /** Tokens a step takes at most, and requests that run at once. */
  stepTokens: number;
  requests: number;
}

/** Microseconds from the start, one entry for each request. */
export interface Served {
  arrived: Float64Array;
  /** Reading began. */
  begun: Float64Array;
  first: Float64Array;
  done: Float64Array;
}

/** What a conversation of `tokens` takes of the room. */
export const roomOf = (room: Room, tokens: number): number => room.groups.reduce((a, g) => a + g.perToken * Math.min(tokens, g.window ?? Number.POSITIVE_INFINITY), room.fixed);

/**
 * Serves the requests in order. `arrivals`: when each one arrives (µs, rising), or a number of clients who each send
 * the next one when their answer is complete (a load test).
 */
export function simulate(e: Engine, requests: readonly Request[], arrivals: ArrayLike<number> | number): Served {
  const n = requests.length;
  const out: Served = { arrived: new Float64Array(n), begun: new Float64Array(n), first: new Float64Array(n), done: new Float64Array(n) };
  const open = typeof arrivals === 'number' ? undefined : arrivals;
  let came = typeof arrivals === 'number' ? Math.min(n, arrivals) : 0;
  let head = 0;
  let clock = 0;
  let steps = 0;
  let used = 0;
  let ended = 0;
  // Writing: the step each one ends in, soonest last. Reading: the tokens still to read.
  const writing: { step: number; request: number }[] = [];
  const reading: { left: number; request: number }[] = [];
  let context = 0;
  const at = (i: number) => requests[i] as Request;
  // vLLM gives a conversation memory as it grows: half of its answer, on average over its life.
  const whole = (i: number) => roomOf(e.room, at(i).prompt + at(i).answer / 2);
  const finish = (i: number) => {
    out.done[i] = clock;
    used -= whole(i);
    ended++;
    if (!open && came < n) out.arrived[came++] = clock;
  };
  while (ended < n) {
    if (open)
      while (came < n && (open[came] as number) <= clock) {
        out.arrived[came] = open[came] as number;
        came++;
      }
    if (writing.length + reading.length === 0 && head === came) {
      clock = (open as ArrayLike<number>)[came] as number;
      continue;
    }
    let left = e.stepTokens - writing.length;
    let tokens = 0;
    let before = 0;
    const read = (r: { left: number; request: number }) => {
      const slice = Math.min(left, r.left);
      before += slice * (at(r.request).prompt - r.left + slice / 2);
      r.left -= slice;
      left -= slice;
      tokens += slice;
    };
    // At most one, and for that one there is always room: the others it began with were read whole.
    for (const r of reading) read(r);
    while (head < came && left > 0 && writing.length + reading.length < e.requests) {
      const need = whole(head);
      // A conversation larger than the whole room is served alone: the plan warns of it elsewhere.
      if (used + need > e.room.total && writing.length + reading.length > 0) break;
      used += need;
      out.begun[head] = clock;
      const r = { left: Math.max(1, at(head).prompt - at(head).cached), request: head++ };
      reading.push(r);
      read(r);
    }
    const load = { writing: writing.length, context: context / Math.max(1, writing.length) };
    let count = 1;
    if (tokens > 0) clock += stepUs(e.cost, { ...load, reading: tokens, before, started: reading.filter((r) => r.left === 0).length });
    else {
      // Nothing to read: the same step again and again until one ends or the next request arrives.
      count = (writing.at(-1) as { step: number }).step - steps;
      const next = open && came < n ? (open[came] as number) - clock : Number.POSITIVE_INFINITY;
      if (next < Number.POSITIVE_INFINITY) count = Math.max(1, Math.min(count, Math.ceil(next / stepUs(e.cost, load))));
      clock += count * stepUs(e.cost, { ...load, context: load.context + (count - 1) / 2 });
    }
    steps += count;
    context += count * writing.length;
    while (writing.length > 0 && (writing.at(-1) as { step: number }).step <= steps) {
      const { request } = writing.pop() as { request: number };
      context -= at(request).prompt + at(request).answer;
      finish(request);
    }
    for (let k = 0; k < reading.length; ) {
      const { left: more, request } = reading[k] as { left: number; request: number };
      if (more > 0) {
        k++;
        continue;
      }
      reading.splice(k, 1);
      out.first[request] = clock;
      const answer = at(request).answer;
      if (answer <= 1) {
        finish(request);
        continue;
      }
      context += at(request).prompt + 1;
      const step = steps + answer - 1;
      let to = writing.length;
      while (to > 0 && (writing[to - 1] as { step: number }).step < step) to--;
      writing.splice(to, 0, { step, request });
    }
  }
  return out;
}
