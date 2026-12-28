/**
 * The web service without its HTTP server: a request in, a status and a JSON value out. src/server.ts runs it on a
 * thread of its own, so that the page and the health probe answer while a plan is being computed.
 *
 *   GET  /api/model     ?id=Qwen/Qwen3-32B: the model on every card (model.ts); the page works the rest out itself
 *   GET  /api/models    models people use now, by size; ?q=words searches
 *   GET  /api/gpus      the cards, their list prices and what they cost to rent
 *   GET  /api/status    where each piece of data came from, and when
 *   POST /api/plan      memory sizing of one model on every card (api.ts planRequestSchema)
 */
import compatJson from '../../data/compat.json';
import { findHfToken } from '../cli/hf-token';
import { cachedFetch, defaultCacheDir } from '../cli/http-cache';
import { plan, type PlanResult } from './api';
import { search, type Suggestions } from './discover';
import { liveData } from './live';
import { modelAnswer, type ModelResult, type Problem } from './model';
import { modelSources, type ModelSource } from './sources';

export interface Reply {
  status: number;
  body: unknown;
}

export interface Service {
  /** The sites models are read from, in order. */
  sources: string[];
  answer(method: string, url: string, body?: string): Promise<Reply>;
  /** Reads what the first visitor would wait for: the listings and the models proposed. */
  readAhead(say: (text: string) => void): Promise<void>;
  /** Keeps the calculation and its record up to date, a small piece at a time (live.ts), when nobody is asking. */
  upkeep(): Promise<void>;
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
const ANSWERS = 50;
/** Models of each list worked out at the start, the others when nobody asks anything. */
const READ_AHEAD = 3;
/** A proposed model that could not be worked out is tried again after this long. */
const AGAIN_MS = 10 * 60 * 1000;
/** Nobody asking for this long: time for the upkeep. */
const QUIET_MS = 60 * 1000;

/** A source that does not answer is said as such, never replaced by old data. */
class Unreachable extends Error {}
async function fromLive<T>(what: string, read: Promise<T>): Promise<T> {
  try {
    return await read;
  } catch (e) {
    throw new Unreachable(`${what}: ${(e as Error).message}`);
  }
}

const STATUS: Record<Problem, number> = { 'bad-request': 400, 'not-found': 404, gated: 422, unreadable: 422, unsized: 422, unreachable: 503 };

export function service({ env, fetch: get, platform, now = Date.now }: ServiceDeps): Service {
  const sources = modelSources(get, { ...env, HF_TOKEN: findHfToken({ env }) }, now);
  const cacheDir = defaultCacheDir(env, platform);
  const files = (s: ModelSource) => cachedFetch(s.fetch, { dir: cacheDir, ...CACHE });
  const live = liveData(get, sources, files, now);
  let askedAt = now();

  // A few at once: each reads the headers of a whole model.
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

  /** A model on every card. */
  const modelOf = async (id: string): Promise<ModelResult> => {
    const [cards, engine] = await Promise.all([fromLive('cards', live.cards.get()), live.engine.get()]);
    return once<ModelResult>(`model ${id}`, () => modelAnswer(id, { sources, cards, engine, kernels: live.kernels(), files, recipe: (names) => live.recipe(names) }));
  };

  /** When a proposed model is to be worked out again: the first visitor who picks a large one would wait a minute for its files. */
  const due = new Map<string, number>();
  const prepare = async (id: string): Promise<void> => {
    const ok = await modelOf(id).then((r) => r.ok, () => false);
    due.set(id, now() + (ok ? CACHE.maxAgeMs : AGAIN_MS));
  };
  const proposed = ({ downloaded, newest }: Suggestions, ofEach?: number) => new Set([...downloaded.slice(0, ofEach), ...newest.slice(0, ofEach)].flatMap((m) => (m.unreadable ? [] : [m.id])));

  const read = async (url: URL): Promise<Reply> => {
    switch (url.pathname) {
      case '/api/gpus':
        return { status: 200, body: await fromLive('cards', live.cards.get()) };
      case '/api/models': {
        const words = url.searchParams.get('q')?.trim().slice(0, 100);
        return { status: 200, body: await fromLive<unknown>('models', words ? search(sources, words) : live.suggestions.get()) };
      }
      case '/api/model': {
        const r = await modelOf(url.searchParams.get('id')?.trim() ?? '');
        return r.ok ? { status: 200, body: r.answer } : { status: STATUS[r.problem], body: { problem: r.problem, error: r.detail } };
      }
      case '/api/status': {
        await Promise.allSettled([live.cards.get(), live.engine.get()]);
        const cards = live.cards.peek();
        const { engine, published } = live.kernels();
        return {
          status: 200,
          body: {
            version: __CLI_VERSION__,
            models: sources.map((s) => s.name),
            cards: cards && { count: cards.value.length, readAt: cards.readAt },
            kernels: { engine, published },
            accuracy: live.accuracy(),
            engine: { checked: compatJson.engines.find((e) => e.engine === 'vllm')?.version, checkedOn: compatJson.checkedOn, latest: live.engine.peek()?.value?.version },
          },
        };
      }
      default:
        return { status: 404, body: { error: 'not found' } };
    }
  };

  const compute = async (text: string): Promise<Reply> => {
    let body: unknown;
    try {
      body = JSON.parse(text);
    } catch (e) {
      return { status: 400, body: { error: (e as Error).message } };
    }
    const gpus = (await fromLive('cards', live.cards.get())).map((c) => c.gpu);
    const [s] = sources as [ModelSource];
    const r = await once<PlanResult>(`plan ${JSON.stringify(body)}`, () => plan(body, { fetch: s.fetch, env: s.env, baseUrl: s.baseUrl, columns: 120, gpus, cacheDir, cachePolicy: CACHE, platform }, gpus));
    return r.ok ? { status: 200, body: r.plan } : { status: r.status, body: { error: r.message } };
  };

  return {
    sources: sources.map((s) => s.name),
    async answer(method, target, body = '') {
      askedAt = now();
      try {
        const url = new URL(target, 'http://localhost');
        if (url.pathname === '/api/plan') return method === 'POST' ? await compute(body) : { status: 405, body: { error: 'use POST' } };
        return method === 'GET' ? await read(url) : { status: 404, body: { error: 'not found' } };
      } catch (e) {
        if (e instanceof Unreachable) return { status: 503, body: { problem: 'unreachable', error: e.message } };
        throw e;
      }
    },
    async readAhead(say) {
      const [models] = await Promise.allSettled([live.suggestions.get(), live.engine.get(), live.recipe([])]);
      say(`suggestions: ${models.status === 'fulfilled' ? 'read' : String(models.reason)}`);
      if (models.status === 'rejected') return;
      // The models the page proposes, one at a time.
      for (const id of proposed(models.value, READ_AHEAD)) await prepare(id);
      say('proposed models read');
    },
    async upkeep() {
      const quiet = () => running === 0 && now() - askedAt >= QUIET_MS;
      while (quiet() && (await live.upkeep()));
      const lists = live.suggestions.peek()?.value;
      for (const id of lists ? proposed(lists) : []) {
        if (!quiet()) return;
        if (now() >= (due.get(id) ?? 0)) await prepare(id);
      }
    },
  };
}
