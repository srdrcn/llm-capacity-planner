/**
 * The busiest minutes, to be played on the screen: which copy each request goes to, when it waits, is read and is
 * written. It is the simulation the closed form is tested against (src/sizing/simulate.ts), cut to what a screen can
 * show: a few copies, the crowd as dots, a second at least for each answer.
 */
import type { Service } from '../sizing/advice';
import { answerLengths, arrivalRate, drawn, promptLengths, randomFrom, type Load } from '../sizing/load';
import { roomOf, simulate, type Engine, type Request, type Served } from '../sizing/simulate';
import { stepUs } from '../sizing/step';

/** One copy and the requests sent to it. */
export interface Run {
  engine: Engine;
  requests: Request[];
  served: Served;
  /** The figure on the screen each request comes from. */
  person: number[];
}

export interface Traffic {
  /** The copies shown, of so many. */
  runs: Run[];
  copies: number;
  /** Figures on the screen, and the people each stands for. */
  figures: number;
  each: number;
  /** One request in so many shows its figure at work: more would make a crowd look busier than it is. */
  every: number;
  /** Seconds of the server that pass in a second of the screen. */
  speed: number;
  /** Where to begin and end, µs. */
  startUs: number;
  endUs: number;
  /** The queue only grows. */
  drowning: boolean;
}

/** What a screen can show. */
export interface Screen {
  copies: number;
  figures: number;
}

const SPEEDS = [500, 200, 100, 50, 20, 10, 5, 2];
/** Requests a second the eye can follow one by one, as a stream (a queue that grows), and the most the screen takes at all. */
const FOLLOWED = 2.5;
const STREAM = 6;
const MOST = 8;
/** Seconds of the screen: the shortest an answer is seen for, and the whole play. */
const SEEN = 1.2;
const PLAY = 90;

/** Requests one finds on full cards, as many as they hold: a long answer is met more often than a short one, and part of it is written. */
function underway(e: Engine, l: Load, random: () => number): Request[] {
  const [prompts, answers] = [promptLengths(l), answerLengths(l)];
  const all: Request[] = [];
  let used = 0;
  while (all.length < e.requests) {
    const some = Array.from({ length: 12 }, () => answers.draw(random));
    let at = random() * some.reduce((a, b) => a + b, 0);
    const whole = some.find((x) => (at -= x) <= 0) as number;
    const answer = Math.max(2, Math.round(whole * random()));
    const prompt = prompts.draw(random) + Math.max(0, whole - answer);
    used += roomOf(e.room, prompt + answer / 2);
    if (used > e.room.total) break;
    all.push({ prompt, cached: prompt - 1, answer });
  }
  return all;
}

export function trafficOf(service: Service, l: Load, screen: Screen, seed = 1): Traffic {
  const { fleet, usual } = service;
  const drowning = !usual.settles;
  const each = arrivalRate(l) / fleet.copies;
  const copies = Math.max(1, Math.min(fleet.copies, screen.copies, Math.floor(MOST / each)));
  const crowded = stepUs(fleet.way.cost, { writing: Math.max(1, usual.hold), context: l.prompt }) / 1e6;
  const stay = l.answer * (drowning ? crowded : 1 / usual.usualTokS);
  const speed = SPEEDS.find((s) => copies * each * s <= (drowning ? STREAM : FOLLOWED) && stay / s >= SEEN) ?? 1;
  // Before the play the cards fill as they would in a few answers' time; where the queue only grows they are full at once.
  const warm = drowning ? speed : 3 * stay;
  const end = warm + PLAY * speed;
  const figures = Math.max(1, Math.min(screen.figures, Math.ceil((l.people * copies) / fleet.copies)));
  const shuffled = Array.from({ length: figures }, (_, i) => i);
  const random = randomFrom(seed);
  for (let i = figures - 1; i > 0; i--) {
    const j = Math.floor(random() * (i + 1));
    [shuffled[i], shuffled[j]] = [shuffled[j] as number, shuffled[i] as number];
  }
  const runs = Array.from({ length: copies }, (_, c): Run => {
    const own = randomFrom(seed + c + 1);
    const { requests, arrivals } = drawn(l, each, end, own);
    if (drowning) {
      const before = underway(fleet.way, l, own);
      requests.unshift(...before);
      arrivals.unshift(...before.map(() => 0));
    }
    // Nobody watches an empty server: somebody comes in the first second.
    if (c === 0 && !((arrivals[0] ?? Number.POSITIVE_INFINITY) < (warm + speed) * 1e6)) {
      arrivals.unshift((warm + speed / 2) * 1e6);
      requests.unshift({ prompt: Math.round(l.prompt), cached: Math.round(l.prompt * l.cached), answer: Math.max(2, Math.round(l.answer)) });
    }
    return { engine: fleet.way, requests, served: simulate(fleet.way, requests, arrivals), person: requests.map((_, k) => shuffled[(k * copies + c) % figures] as number) };
  });
  const people = (l.people * copies) / fleet.copies / figures;
  return { runs, copies: fleet.copies, figures, each: people, every: Math.max(1, Math.round(people)), speed, startUs: warm * 1e6, endUs: end * 1e6, drowning };
}

/** A copy at one moment. */
export interface Moment {
  /** Every request before this one is finished. */
  from: number;
  /** Requests in the queue, the next one first. */
  waiting: number[];
  /** Requests on the cards, with the share of their answer that is written (0 while the question is read). */
  running: { request: number; share: number }[];
  /** Share of the memory for conversations they take. */
  used: number;
}

/** `from`: the `from` of an earlier moment, to skip what was over then. */
export function momentOf({ engine, requests, served }: Run, atUs: number, from = 0): Moment {
  const m: Moment = { from, waiting: [], running: [], used: 0 };
  let over = true;
  for (let i = from; i < requests.length && (served.arrived[i] as number) <= atUs; i++) {
    const [begun, first, done] = [served.begun[i], served.first[i], served.done[i]] as [number, number, number];
    if (done <= atUs) {
      if (over) m.from = i + 1;
      continue;
    }
    over = false;
    if (begun > atUs) {
      m.waiting.push(i);
      continue;
    }
    const share = atUs <= first ? 0 : (atUs - first) / (done - first);
    const { prompt, answer } = requests[i] as Request;
    m.running.push({ request: i, share });
    m.used += roomOf(engine.room, prompt + answer * share) / engine.room.total;
  }
  m.used = Math.min(1, m.used);
  return m;
}

/** Moments looked at for the one below. */
const LOOKS = 90;

/** The moment of the play with the most requests on the cards: what a picture that does not move shows. */
export function fullestUs(t: Traffic): number {
  const times = Array.from({ length: LOOKS }, (_, i) => t.startUs + ((t.endUs - t.startUs) * (i + 0.5)) / LOOKS);
  const at = (us: number) => t.runs.reduce((n, run) => n + momentOf(run, us).running.length, 0);
  return times.reduce((best, us) => (at(us) > at(best) ? us : best));
}
