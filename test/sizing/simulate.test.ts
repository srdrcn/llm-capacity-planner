import fc from 'fast-check';
import { describe, expect, it } from 'vitest';
import { roomOf, simulate, type Engine, type Request, type Served } from '../../src/sizing/simulate';
import { stepUs, type StepCost } from '../../src/sizing/step';
import { wayOf } from '../helpers/answers';

const cost = (over: Partial<StepCost> = {}): StepCost => ({ fixed: 1000, token: 0, write: [0, 0], read: [0, 0], look: [], word: [0, 0], ...over });
const engine = (over: Partial<Engine> = {}): Engine => ({ cost: cost(), room: { total: 1e6, fixed: 0, groups: [{ window: null, perToken: 1 }] }, stepTokens: 1000, requests: 64, ...over });
const ask = (prompt: number, answer: number, cached = 0): Request => ({ prompt, cached, answer });
const list = (v: Float64Array) => [...v];

/** The same engine one step at a time, written as plainly as it can be: what simulate.ts is held against. */
function plainly(e: Engine, requests: readonly Request[], arrivals: readonly number[] | number): Served {
  const n = requests.length;
  const out = { arrived: new Float64Array(n), begun: new Float64Array(n), first: new Float64Array(n), done: new Float64Array(n) };
  const waiting: number[] = [];
  let on: { i: number; left: number; written: number }[] = [];
  let [came, clock, ended] = [typeof arrivals === 'number' ? Math.min(n, arrivals) : 0, 0, 0];
  for (let i = 0; i < came; i++) waiting.push(i);
  const whole = (i: number) => roomOf(e.room, requests[i]!.prompt + requests[i]!.answer / 2);
  while (ended < n) {
    if (typeof arrivals !== 'number') while (came < n && arrivals[came]! <= clock) { out.arrived[came] = arrivals[came]!; waiting.push(came++); }
    if (on.length === 0 && waiting.length === 0) { clock = (arrivals as readonly number[])[came]!; continue; }
    const writing = on.filter((r) => r.left === 0);
    let left = e.stepTokens - writing.length;
    let [reading, before, started] = [0, 0, 0];
    const read = (r: (typeof on)[number]) => {
      const part = Math.min(left, r.left);
      const done = requests[r.i]!.prompt - r.left;
      before += part * (done + part / 2);
      reading += part;
      left -= part;
      r.left -= part;
      if (r.left === 0) started++;
    };
    const context = writing.reduce((a, r) => a + requests[r.i]!.prompt + r.written, 0) / Math.max(1, writing.length);
    for (const r of on) if (r.left > 0 && left > 0) read(r);
    while (waiting.length > 0 && left > 0 && on.length < e.requests) {
      const i = waiting[0]!;
      if (on.reduce((a, r) => a + whole(r.i), 0) + whole(i) > e.room.total && on.length > 0) break;
      waiting.shift();
      out.begun[i] = clock;
      const r = { i, left: Math.max(1, requests[i]!.prompt - requests[i]!.cached), written: 0 };
      on.push(r);
      read(r);
    }
    clock += stepUs(e.cost, { writing: writing.length, context, reading, before, started });
    for (const r of writing) r.written++;
    for (const r of on) if (r.left === 0 && r.written === 0) { r.written = 1; out.first[r.i] = clock; }
    for (const r of on.filter((x) => x.written >= requests[x.i]!.answer)) {
      out.done[r.i] = clock;
      ended++;
      if (typeof arrivals === 'number' && came < n) { out.arrived[came] = clock; waiting.push(came++); }
    }
    on = on.filter((r) => r.written < requests[r.i]!.answer);
  }
  return out;
}

describe('simulate', () => {
  it('one request: read in a step, or in several when it is longer than one, then a word each step', () => {
    const s = simulate(engine(), [ask(500, 11), ask(2500, 2)], [5000, 100_000]);
    expect([list(s.arrived), list(s.begun), list(s.first), list(s.done)]).toEqual([[5000, 100_000], [5000, 100_000], [6000, 103_000], [16_000, 104_000]]);
  });

  it('what the engine still has is not read again, but for one token', () => {
    const s = simulate(engine({ cost: cost({ read: [0, 1] }) }), [ask(500, 1, 400), ask(500, 1, 500)], [0, 10_000]);
    expect(list(s.first)).toEqual([1100, 11_001]);
    expect(list(s.done)).toEqual(list(s.first));
  });

  it('a request waits until the memory, a place or the room of a step is free', () => {
    const full = simulate(engine({ room: { total: 250, fixed: 0, groups: [{ window: null, perToken: 1 }] } }), [ask(100, 10), ask(100, 10), ask(100, 10)], [0, 0, 0]);
    expect(list(full.begun)).toEqual([0, 0, 10_000]);
    const places = simulate(engine({ requests: 2 }), [ask(100, 10), ask(100, 10), ask(100, 10)], [0, 0, 0]);
    expect(list(places.begun)).toEqual([0, 0, 10_000]);
    const step = simulate(engine({ stepTokens: 150 }), [ask(100, 3), ask(100, 3), ask(100, 3)], [0, 0, 0]);
    expect(list(step.begun)).toEqual([0, 0, 1000]);
    expect(list(step.first)).toEqual([1000, 2000, 3000]);
  });

  it('a conversation larger than all the memory is served, alone', () => {
    const s = simulate(engine({ room: { total: 50, fixed: 0, groups: [{ window: null, perToken: 1 }] } }), [ask(100, 5), ask(10, 5)], [0, 0]);
    expect(list(s.begun)).toEqual([0, 5000]);
  });

  it('a load test: each client sends the next request when its answer is complete', () => {
    const s = simulate(engine(), Array.from({ length: 5 }, () => ask(10, 4)), 2);
    expect(list(s.arrived)).toEqual([0, 0, 4000, 4000, 8000]);
    expect(list(simulate(engine(), [ask(10, 4)], 8).done)).toEqual([4000]);
  });

  it('a conversation takes a part for each token, of a window at most, and one of its own', () => {
    expect(roomOf({ total: 1, fixed: 7, groups: [{ window: 100, perToken: 2 }, { window: null, perToken: 1 }] }, 300)).toBe(7 + 200 + 300);
  });

  const some = fc.array(fc.record({ prompt: fc.integer({ min: 1, max: 1500 }), share: fc.integer({ min: 0, max: 4 }), answer: fc.integer({ min: 1, max: 60 }), gap: fc.integer({ min: 0, max: 40_000 }) }), { minLength: 1, maxLength: 25 });
  const asked = (all: { prompt: number; share: number; answer: number }[]) => all.map((r) => ask(r.prompt, r.answer, Math.floor((r.prompt * r.share) / 4)));
  const limits = { stepTokens: fc.integer({ min: 100, max: 2000 }), requests: fc.integer({ min: 1, max: 12 }), total: fc.integer({ min: 1000, max: 20_000 }) };

  it('passing many steps at once gives exactly what one step after the other does', () => {
    fc.assert(
      fc.property(some, limits.stepTokens, limits.requests, limits.total, fc.option(fc.integer({ min: 1, max: 6 })), (all, stepTokens, requests, total, clients) => {
        // Between arrivals the number of steps is an estimate when they grow longer; between answers it is known.
        const look = clients === null ? [] : [{ window: null, write: 0.05, read: 0.002 }];
        const e = engine({ stepTokens, requests, room: { total, fixed: 5, groups: [{ window: null, perToken: 1 }] }, cost: cost({ token: 3, write: [50, 2], read: [70, 1], word: [10, 1], look }) });
        let at = 0;
        const when = clients ?? all.map((r) => (at += r.gap));
        const [fast, slow] = [simulate(e, asked(all), when), plainly(e, asked(all), when)];
        for (const key of ['arrived', 'begun', 'first', 'done'] as const) list(fast[key]).forEach((t, i) => expect(t, `${key} of ${i}`).toBeCloseTo(slow[key][i]!, 3));
      }),
      { numRuns: 400 },
    );
  });

  it('on a real card, where steps grow with the conversations, the two stay together', () => {
    const e = { ...wayOf('gpt-oss-120b', 'H100'), stepTokens: 2048 };
    fc.assert(
      fc.property(some, (all) => {
        let at = 0;
        const when = all.map((r) => (at += r.gap));
        const [fast, slow] = [simulate(e, asked(all), when), plainly(e, asked(all), when)];
        list(fast.done).forEach((t, i) => expect(Math.abs(t / slow.done[i]! - 1)).toBeLessThan(0.02));
      }),
      { numRuns: 60 },
    );
  });
});
