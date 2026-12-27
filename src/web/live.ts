/**
 * What the web service knows from outside, each kept for a while and read again by itself: the cards, the model
 * suggestions, the speed measurements and the engine's latest release. Only answers read live are kept, in memory:
 * when one is too old and its source does not answer, the caller is told so instead of getting the old one.
 */
import { HubClient } from '../hub/client';
import { useLearnedSpeed } from '../planner/calibration';
import { liveCards, type Card } from './cards';
import { suggest, type Suggestions } from './discover';
import type { ModelSource } from './sources';
import { crossPoints, learn, livePoints, type SpeedCheck } from './speed';

const HOUR = 60 * 60 * 1000;

/** A value read again when it is older than its age limit; callers at the same moment share one reading. */
export interface Refreshed<T> {
  get(): Promise<T>;
  /** The value now, without reading: undefined before the first one or when it is too old. */
  peek(): { value: T; readAt: string } | undefined;
}

export function refreshed<T>(read: () => Promise<T>, maxAgeMs: number | ((value: T) => number), now: () => number = Date.now): Refreshed<T> {
  let kept: { value: T; at: number } | undefined;
  let running: Promise<T> | undefined;
  const limit = (value: T) => (typeof maxAgeMs === 'number' ? maxAgeMs : maxAgeMs(value));
  const fresh = () => (kept && now() - kept.at < limit(kept.value) ? kept : undefined);
  return {
    peek: () => {
      const k = fresh();
      return k && { value: k.value, readAt: new Date(k.at).toISOString() };
    },
    get: () => {
      const k = fresh();
      if (k) return Promise.resolve(k.value);
      running ??= read()
        .then((value) => {
          kept = { value, at: now() };
          return value;
        })
        .finally(() => {
          running = undefined;
        });
      return running;
    },
  };
}

export interface Live {
  cards: Refreshed<Card[]>;
  suggestions: Refreshed<Suggestions>;
  /** How the speed values in use were checked, and when; undefined when the measurements were never read. */
  speed: Refreshed<(SpeedCheck & { learnedAt: string }) | undefined>;
  /** The latest vLLM release; undefined when it could not be read. */
  engine: Refreshed<string | undefined>;
}

export const ENGINE_URL = 'https://pypi.org/pypi/vllm/json';

/** `hubFetch` reads a source's model files (the server puts its cache in it). */
export function liveData(get: typeof fetch, sources: readonly ModelSource[], hubFetch: (s: ModelSource) => typeof fetch, now: () => number = Date.now): Live {
  const cards = refreshed(() => liveCards(get), 24 * HOUR, now);
  // A source that gave nothing is asked again within the hour.
  const daily = (value: unknown) => (value === undefined ? HOUR : 24 * HOUR);
  let checked: Awaited<ReturnType<Live['speed']['get']>>;
  return {
    cards,
    suggestions: refreshed(() => suggest(sources, now()), 6 * HOUR, now),
    // These are the planner's coefficients, not facts about a model or a card: when the measurements cannot be read,
    // the last ones learned stay in use, with their date (at first, the values the planner ships with).
    speed: refreshed(
      async () => {
        const gpus = (await cards.get()).map((c) => c.gpu);
        for (const s of sources) {
          const hub = new HubClient({ fetch: hubFetch(s), baseUrl: s.baseUrl, getToken: () => s.env.HF_TOKEN });
          const [points, cross] = await Promise.all([livePoints(get, hub, gpus), crossPoints(get, hub, gpus)]);
          if (points.length === 0) continue;
          const { check, speed } = learn(points, cross);
          useLearnedSpeed(speed);
          checked = { ...check, learnedAt: new Date(now()).toISOString() };
          return checked;
        }
        return checked;
      },
      (value) => (value && now() - Date.parse(value.learnedAt) < 24 * HOUR ? 24 * HOUR : HOUR),
      now,
    ),
    engine: refreshed(
      async () => {
        try {
          const res = await get(ENGINE_URL);
          return res.ok ? ((await res.json()) as { info?: { version?: string } }).info?.version : undefined;
        } catch {
          return undefined;
        }
      },
      daily,
      now,
    ),
  };
}
