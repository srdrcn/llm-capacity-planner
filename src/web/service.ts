/**
 * The web service without its HTTP server: a request in, a status and a JSON value out. src/server.ts runs it on a
 * thread of its own, so that the page and the health probe answer while a plan is being computed.
 *
 *   POST /api/advise    what to buy for a number of people (advice.ts adviceRequestSchema)
 *   GET  /api/models    models people use now, by size; ?q=words searches
 *   GET  /api/gpus      the cards and their list prices
 *   GET  /api/status    where each piece of data came from, and when
 *   POST /api/plan      memory sizing of one model on every card (api.ts planRequestSchema)
 */
import compatJson from '../../data/compat.json';
import { findHfToken } from '../cli/hf-token';
import { cachedFetch, defaultCacheDir } from '../cli/http-cache';
import { advise, type AdviceProblem, type AdviceResult } from './advice';
import { plan, type PlanResult } from './api';
import { search, SIZES } from './discover';
import { liveData } from './live';
import { modelSources, type ModelSource } from './sources';

export interface Reply {
  status: number;
  body: unknown;
}

export interface Service {
  /** The sites models are read from, in order. */
  sources: string[];
  answer(method: string, url: string, body?: string): Promise<Reply>;
  /** Reads what the first visitor would wait for: the listings, the measurements and the models proposed. */
  readAhead(say: (text: string) => void): Promise<void>;
}

export interface ServiceDeps {
  env: Record<string, string | undefined>;
  fetch: typeof fetch;
  platform: NodeJS.Platform;
  now?: () => number;
}

const HOUR = 60 * 60 * 1000;
/** Model headers are kept for a few hours, and never used past that. */
const CACHE = { maxAgeMs: 6 * HOUR, stale: false };
/** The same question is computed once an hour. */
const ANSWER_MS = HOUR;
const ANSWERS = 200;

/** A source that does not answer is said as such, never replaced by old data. */
class Unreachable extends Error {}
async function fromLive<T>(what: string, read: Promise<T>): Promise<T> {
  try {
    return await read;
  } catch (e) {
    throw new Unreachable(`${what}: ${(e as Error).message}`);
  }
}

const STATUS: Record<AdviceProblem, number> = { 'bad-request': 400, 'not-found': 404, gated: 422, unreadable: 422, unreachable: 503 };

export function service({ env, fetch: get, platform, now = Date.now }: ServiceDeps): Service {
  const sources = modelSources(get, { ...env, HF_TOKEN: findHfToken({ env }) }, now);
  const cacheDir = defaultCacheDir(env, platform);
  const planning = { cacheDir, cachePolicy: CACHE, platform };
  const live = liveData(get, sources, (s: ModelSource) => cachedFetch(s.fetch, { dir: cacheDir, ...CACHE }), now);

  // A few plans at once: each reads the headers of a whole model.
  const most = Math.max(1, Number(env.PLAN_CONCURRENCY) || 4);
  let running = 0;
  const waiting: (() => void)[] = [];
  const limited = async <T>(fn: () => Promise<T>): Promise<T> => {
    if (running >= most) await new Promise<void>((r) => waiting.push(r));
    running++;
    try {
      return await fn();
    } finally {
      running--;
      waiting.shift()?.();
    }
  };

  const answers = new Map<string, { at: number; value: Promise<unknown> }>();
  /** Computes an answer once: who asks the same meanwhile waits for it, and only a good one is kept. */
  const once = <T extends { ok: boolean }>(key: string, compute: () => Promise<T>): Promise<T> => {
    const kept = answers.get(key);
    if (kept && now() - kept.at < ANSWER_MS) return kept.value as Promise<T>;
    const value = limited(compute);
    const entry = { at: now(), value };
    const drop = () => {
      if (answers.get(key) === entry) answers.delete(key);
    };
    value.then((v) => v.ok || drop(), drop);
    answers.set(key, entry);
    if (answers.size > ANSWERS) answers.delete(answers.keys().next().value as string);
    return value;
  };

  const read = async (url: URL): Promise<Reply> => {
    switch (url.pathname) {
      case '/api/gpus':
        return { status: 200, body: await fromLive('cards', live.cards.get()) };
      case '/api/models': {
        const words = url.searchParams.get('q')?.trim().slice(0, 100);
        return { status: 200, body: await fromLive<unknown>('models', words ? search(sources, words) : live.suggestions.get()) };
      }
      case '/api/status': {
        await Promise.allSettled([live.cards.get(), live.speed.get(), live.engine.get()]);
        const cards = live.cards.peek();
        return {
          status: 200,
          body: {
            version: __CLI_VERSION__,
            models: sources.map((s) => s.name),
            cards: cards && { count: cards.value.length, readAt: cards.readAt },
            speed: live.speed.peek(),
            engine: { checked: compatJson.engines.find((e) => e.engine === 'vllm')?.version, checkedOn: compatJson.checkedOn, latest: live.engine.peek()?.value },
          },
        };
      }
      default:
        return { status: 404, body: { error: 'not found' } };
    }
  };

  const compute = async (path: '/api/advise' | '/api/plan', text: string): Promise<Reply> => {
    let body: unknown;
    try {
      body = JSON.parse(text);
    } catch (e) {
      return { status: 400, body: { error: (e as Error).message } };
    }
    const cards = await fromLive('cards', live.cards.get());
    // The speed values are learned once at the start: the first answers wait for them.
    await live.speed.get().catch(() => undefined);
    const key = `${path} ${JSON.stringify(body)}`;
    if (path === '/api/advise') {
      const r = await once<AdviceResult>(key, () => advise(body, { sources, cards, plan: planning }));
      return r.ok ? { status: 200, body: r.advice } : { status: STATUS[r.problem], body: { problem: r.problem, error: r.detail } };
    }
    const gpus = cards.map((c) => c.gpu);
    const [s] = sources as [ModelSource];
    const r = await once<PlanResult>(key, () => plan(body, { fetch: s.fetch, env: s.env, baseUrl: s.baseUrl, columns: 120, gpus, ...planning }, gpus));
    return r.ok ? { status: 200, body: r.plan } : { status: r.status, body: { error: r.message } };
  };

  return {
    sources: sources.map((s) => s.name),
    async answer(method, target, body = '') {
      try {
        const url = new URL(target, 'http://localhost');
        if (url.pathname === '/api/advise' || url.pathname === '/api/plan') return method === 'POST' ? await compute(url.pathname, body) : { status: 405, body: { error: 'use POST' } };
        return method === 'GET' ? await read(url) : { status: 404, body: { error: 'not found' } };
      } catch (e) {
        if (e instanceof Unreachable) return { status: 503, body: { problem: 'unreachable', error: e.message } };
        throw e;
      }
    },
    async readAhead(say) {
      const [models, , speed] = await Promise.allSettled([live.suggestions.get(), live.engine.get(), live.speed.get()]);
      const check = speed.status === 'fulfilled' ? speed.value : undefined;
      say(
        `suggestions: ${models.status === 'fulfilled' ? 'read' : String(models.reason)}; speed: ${
          speed.status === 'rejected' ? String(speed.reason) : check ? `${check.points} runs, ${check.cross ? `${check.cross.points} to check on` : 'no second source'}, ${check.accepted ? 'learned' : 'shipped values kept'}` : 'no measurements'
        }`,
      );
      if (models.status === 'rejected') return;
      // The models the page proposes, one at a time.
      for (const size of SIZES) {
        const first = models.value.sizes[size][0];
        if (first) await this.answer('POST', '/api/advise', JSON.stringify({ model: first.id, people: 1 }));
      }
      say('proposed models read');
    },
  };
}
