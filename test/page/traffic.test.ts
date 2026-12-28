import { beforeAll, describe, expect, it } from 'vitest';
import { fullestUs, momentOf, trafficOf, type Moment, type Run, type Traffic } from '../../src/page/traffic';
import { serviceOf, type Service } from '../../src/sizing/advice';
import { usual, type Load } from '../../src/sizing/load';
import { bestUse, rated } from '../../src/sizing/size';
import { cardOf, type Sample } from '../helpers/answers';

const SCREEN = { copies: 6, figures: 80 };
const at = (people: number, over: Partial<Load> = {}): Load => ({ ...usual('chat', people, true), ...over });
function service(sample: Sample, card: string, cards: number, l: Load): Service {
  const c = cardOf(sample, card);
  return serviceOf(bestUse(c.ways.map((w) => rated(w, l)), cards, c.perServer, l)!, l);
}
/** Moments of a copy through the play, each found from the one before. */
function play(t: Traffic, run: Run, steps = 200): Moment[] {
  let from = 0;
  return Array.from({ length: steps }, (_, i) => {
    const m = momentOf(run, t.startUs + ((t.endUs - t.startUs) * i) / steps, from);
    from = m.from;
    return m;
  });
}

describe('the busiest minutes on the screen', () => {
  const l = at(1500);
  let s: Service;
  let t: Traffic;
  beforeAll(() => {
    s = service('gpt-oss-120b', 'H200', 4, l);
    t = trafficOf(s, l, SCREEN);
  });

  it('shows a few copies with the requests each gets, fast enough to see answers come and go', () => {
    expect(t).toMatchObject({ copies: s.fleet.copies, drowning: false });
    expect(t.runs.length).toBeLessThanOrEqual(s.fleet.copies);
    expect(t.speed).toBeGreaterThan(1);
    // Two and a half requests a second at the most, over all copies shown.
    const seconds = (t.endUs - t.startUs) / 1e6 / t.speed;
    const came = t.runs.reduce((n, r) => n + r.served.arrived.filter((a) => a >= t.startUs && a < t.endUs).length, 0);
    expect(seconds).toBeCloseTo(90, 6);
    expect(came / seconds).toBeLessThan(3);
    expect(came / seconds).toBeGreaterThan(0.2);
  });

  it('each figure stands for as many people, and every request belongs to one', () => {
    expect(t.figures).toBeLessThanOrEqual(SCREEN.figures);
    expect(t.figures * t.each).toBeCloseTo((l.people * t.runs.length) / t.copies, 6);
    expect(t.every).toBe(Math.round(t.each));
    for (const run of t.runs) {
      expect(run.person).toHaveLength(run.requests.length);
      expect(run.person.every((p) => Number.isInteger(p) && p >= 0 && p < t.figures)).toBe(true);
    }
    // They come from all over the crowd, not from one corner.
    expect(new Set(t.runs.flatMap((r) => r.person.slice(0, 40))).size).toBeGreaterThan(20);
  });

  it('is the same play every time', () => {
    expect(trafficOf(s, l, SCREEN)).toEqual(t);
    expect(trafficOf(s, l, SCREEN, 2)).not.toEqual(t);
  });

  it('as many are written at once as the calculation says', () => {
    const running = t.runs.flatMap((r) => play(t, r).map((m) => m.running.length));
    const mean = running.reduce((a, b) => a + b, 0) / running.length;
    expect(mean / s.usual.mean).toBeGreaterThan(0.6);
    expect(mean / s.usual.mean).toBeLessThan(1.6);
  });

  it('a moment: who waits, who is being answered and how far, how full the memory is', () => {
    const [run] = t.runs as [Run];
    const { served } = run;
    for (const [i, m] of play(t, run).entries()) {
      const us = t.startUs + ((t.endUs - t.startUs) * i) / 200;
      for (const { request, share } of m.running) {
        expect(served.begun[request]!).toBeLessThanOrEqual(us);
        expect(served.done[request]!).toBeGreaterThan(us);
        expect(share).toBeGreaterThanOrEqual(0);
        expect(share).toBeLessThan(1);
        if (us <= served.first[request]!) expect(share).toBe(0);
      }
      for (const request of m.waiting) expect(served.begun[request]!).toBeGreaterThan(us);
      expect(m.used).toBeGreaterThanOrEqual(0);
      expect(m.used).toBeLessThanOrEqual(1);
      // Nothing is lost by going on from the moment before.
      expect({ ...momentOf(run, us), from: m.from }).toEqual(m);
    }
  });

  it('a picture that does not move shows the fullest moment', () => {
    const us = fullestUs(t);
    const n = (x: number) => t.runs.reduce((a, r) => a + momentOf(r, x).running.length, 0);
    for (let i = 0; i < 20; i++) expect(n(us)).toBeGreaterThanOrEqual(n(t.startUs + ((t.endUs - t.startUs) * (i + 0.5)) / 90));
  });
});

describe('other crowds', () => {
  it('too few cards: they are full from the start and the queue only grows', () => {
    const l = at(9000);
    const s = service('gpt-oss-120b', 'H100', 1, l);
    const t = trafficOf(s, l, SCREEN);
    expect(t.drowning).toBe(true);
    const [run] = t.runs as [Run];
    const waiting = play(t, run, 10).map((m) => m.waiting.length);
    expect(play(t, run, 10)[0]!.running.length).toBeGreaterThan(5);
    expect(waiting.at(-1)!).toBeGreaterThan(waiting[0]!);
    expect(play(t, run, 10).every((m) => m.used > 0.5)).toBe(true);
  });

  it('a card that holds few requests at once has no more than those at work', () => {
    const l = at(9000);
    const s = service('gpt-oss-120b', 'H100', 1, l);
    const few: Service = { ...s, fleet: { ...s.fleet, way: { ...s.fleet.way, requests: 3 } } };
    const t = trafficOf(few, l, SCREEN);
    expect(Math.max(...play(t, t.runs[0]!, 50).map((m) => m.running.length))).toBeLessThanOrEqual(3);
  });

  it('one person: somebody comes in the first second all the same', () => {
    const l = at(1, { perHour: 0.01 });
    const s = service('qwen3.5-9b', 'L40S', 1, l);
    const t = trafficOf(s, l, SCREEN);
    expect(t).toMatchObject({ figures: 1, each: 1, every: 1, copies: 1 });
    const first = t.runs[0]!.served.arrived[0]! - t.startUs;
    expect(first / 1e6 / t.speed).toBeLessThan(1);
    // Many copies for few people: the first one gets the visitor.
    const many = trafficOf({ ...s, fleet: { ...s.fleet, copies: 5 } }, l, SCREEN);
    expect(many.runs.map((r) => r.requests.length > 0)[0]).toBe(true);
  });

  it('short answers are shown at their real speed', () => {
    const l = at(3000, { answer: 20, thinking: 0, answerSpread: 0, perHour: 60, prompt: 200 });
    const t = trafficOf(service('qwen3.5-9b', 'B200', 1, l), l, SCREEN);
    expect(t.speed).toBe(1);
  });
});
