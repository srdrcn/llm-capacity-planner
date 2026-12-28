/**
 * The busiest minutes, to be played on the screen: which copy each request goes to, when it waits, is read and is
 * written. It is the simulation the closed form is tested against (src/sizing/simulate.ts), cut to what a screen can
 * show: a few copies, a few dozen people, a second at least for each answer.
 */
import type { Service } from '../sizing/advice';
import { arrivalRate, drawn, randomFrom, type Load } from '../sizing/load';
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
/** Requests a second the eye can follow, and the most the screen takes at all. */
const FOLLOWED = 2.5;
const MOST = 8;
/** Seconds of the screen: the shortest an answer is seen for, and the whole play. */
const SEEN = 1.2;
const PLAY = 90;

export function trafficOf(service: Service, l: Load, screen: Screen, seed = 1): Traffic {
  const { fleet, usual } = service;
  const each = arrivalRate(l) / fleet.copies;
  const copies = Math.max(1, Math.min(fleet.copies, screen.copies, Math.floor(MOST / each)));
  const crowded = stepUs(fleet.way.cost, { writing: Math.max(1, usual.hold), context: l.prompt }) / 1e6;
  const stay = l.answer * (usual.settles ? 1 / usual.usualTokS : crowded);
  const speed = SPEEDS.find((s) => copies * each * s <= FOLLOWED && stay / s >= SEEN) ?? 1;
  const warm = usual.settles ? 3 * stay : 0;
  const end = warm + PLAY * speed;
  const figures = Math.max(1, Math.min(screen.figures, Math.ceil((l.people * copies) / fleet.copies)));
  const shuffled = Array.from({ length: figures }, (_, i) => i);
  const random = randomFrom(seed);
  for (let i = figures - 1; i > 0; i--) {
    const j = Math.floor(random() * (i + 1));
    [shuffled[i], shuffled[j]] = [shuffled[j] as number, shuffled[i] as number];
  }
  const runs = Array.from({ length: copies }, (_, c): Run => {
    const { requests, arrivals } = drawn(l, each, end, randomFrom(seed + c + 1));
    // Nobody watches an empty server: somebody comes in the first second.
    if (c === 0 && !((arrivals[0] ?? Number.POSITIVE_INFINITY) < (warm + speed) * 1e6)) {
      arrivals.unshift((warm + speed / 2) * 1e6);
      requests.unshift({ prompt: Math.round(l.prompt), cached: Math.round(l.prompt * l.cached), answer: Math.max(2, Math.round(l.answer)) });
    }
    return { engine: fleet.way, requests, served: simulate(fleet.way, requests, arrivals), person: requests.map((_, k) => shuffled[(k * copies + c) % figures] as number) };
  });
  return { runs, copies: fleet.copies, figures, each: (l.people * copies) / fleet.copies / figures, speed, startUs: warm * 1e6, endUs: end * 1e6, drowning: !usual.settles };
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
