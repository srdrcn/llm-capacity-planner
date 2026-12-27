/**
 * Entry of the web service: `node out/server.mjs` (scripts/build-server.mjs), the page and its JSON API.
 *
 *   GET  /              the page (src/web/index.html)
 *   POST /api/advise    what to buy for a number of people (src/web/advice.ts adviceRequestSchema)
 *   GET  /api/models    models people use now, by size; ?q=words searches
 *   GET  /api/gpus      the cards and their list prices
 *   GET  /api/status    where each piece of data came from, and when
 *   POST /api/plan      memory sizing of one model on every card (src/web/api.ts planRequestSchema)
 *   GET  /healthz       liveness / readiness
 *
 * Models, cards, prices and speed measurements are all read live (src/web/live.ts): the service ships no list of its
 * own. Like main.ts this only wires the process (port, environment, network, files) into src/web, which the tests
 * cover. Environment: PORT (8080), MODEL_SOURCES (modelscope,huggingface), HF_TOKEN, HF_ENDPOINT, HTTPS_PROXY /
 * NO_PROXY, XDG_CACHE_HOME (where model headers are kept for a few hours), PLAN_CONCURRENCY (4 plans at once).
 */
import { spawnSync } from 'node:child_process';
import { createServer, type IncomingMessage, type ServerResponse } from 'node:http';
import compatJson from '../data/compat.json';
import { findHfToken } from './cli/hf-token';
import { cachedFetch, defaultCacheDir } from './cli/http-cache';
import { advise, type AdviceProblem, type AdviceResult } from './web/advice';
import { plan, type PlanResult } from './web/api';
import { search, SIZES } from './web/discover';
import page from './web/index.html';
import { liveData } from './web/live';
import { modelSources, type ModelSource } from './web/sources';

const env = process.env;

// Node's fetch honours HTTPS_PROXY only with NODE_USE_ENV_PROXY=1, set before Node starts (as main.ts does).
if ((env.HTTPS_PROXY || env.https_proxy || env.HTTP_PROXY || env.http_proxy) && env.NODE_USE_ENV_PROXY !== '1') {
  const r = spawnSync(process.execPath, process.argv.slice(1), { stdio: 'inherit', env: { ...env, NODE_USE_ENV_PROXY: '1' } });
  process.exit(r.status ?? 1);
}

const token = findHfToken({ env });
/** Every request gives up after a while: a site that hangs must not hold the page. */
const get: typeof fetch = (input, init) => fetch(input, { ...init, signal: AbortSignal.timeout(30_000) });
const sources = modelSources(get, { ...env, HF_TOKEN: token });

/** Model headers are kept for a few hours, and never used past that. */
const CACHE = { maxAgeMs: 6 * 60 * 60 * 1000, stale: false };
const cacheDir = defaultCacheDir(env, process.platform);
const planning = { cacheDir, cachePolicy: CACHE, platform: process.platform, localGpu: () => Promise.resolve(undefined) };
const live = liveData(get, sources, (s: ModelSource) => cachedFetch(s.fetch, { dir: cacheDir, ...CACHE }));

// Answers kept for an hour: the same question is computed once.
const ANSWER_MS = 60 * 60 * 1000;
const answers = new Map<string, { at: number; value: unknown }>();
async function once<T extends { ok: boolean }>(key: string, compute: () => Promise<T>): Promise<T> {
  const kept = answers.get(key);
  if (kept && Date.now() - kept.at < ANSWER_MS) return kept.value as T;
  const value = await limited(compute);
  if (value.ok) {
    answers.set(key, { at: Date.now(), value });
    while (answers.size > 200) answers.delete(answers.keys().next().value as string);
  }
  return value;
}

// A few plans at once: each reads safetensors headers and plans hundreds of layouts.
const MAX_RUNNING = Math.max(1, Number(env.PLAN_CONCURRENCY) || 4);
let running = 0;
const waiting: (() => void)[] = [];
async function limited<T>(fn: () => Promise<T>): Promise<T> {
  if (running >= MAX_RUNNING) await new Promise<void>((r) => waiting.push(r));
  running++;
  try {
    return await fn();
  } finally {
    running--;
    waiting.shift()?.();
  }
}

function send(res: ServerResponse, status: number, body: unknown, type = 'application/json; charset=utf-8'): void {
  const text = typeof body === 'string' ? body : JSON.stringify(body);
  res.writeHead(status, { 'content-type': type, 'cache-control': 'no-store', 'x-content-type-options': 'nosniff' });
  res.end(text);
}

async function readBody(req: IncomingMessage, limit = 16 * 1024): Promise<string> {
  let size = 0;
  const chunks: Buffer[] = [];
  for await (const chunk of req) {
    size += (chunk as Buffer).length;
    if (size > limit) throw Object.assign(new Error('request body too large'), { status: 413 });
    chunks.push(chunk as Buffer);
  }
  return Buffer.concat(chunks).toString('utf8');
}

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

async function handle(req: IncomingMessage, res: ServerResponse): Promise<void> {
  const url = new URL(req.url ?? '/', 'http://localhost');
  if (req.method === 'GET') {
    if (url.pathname === '/' || url.pathname === '/index.html') return send(res, 200, page, 'text/html; charset=utf-8');
    if (url.pathname === '/healthz') return send(res, 200, { ok: true });
    if (url.pathname === '/api/gpus') return send(res, 200, await fromLive('cards', live.cards.get()));
    if (url.pathname === '/api/models') {
      const words = url.searchParams.get('q')?.trim().slice(0, 100);
      return send(res, 200, words ? await fromLive('models', search(sources, words)) : await fromLive('models', live.suggestions.get()));
    }
    if (url.pathname === '/api/status') {
      await Promise.allSettled([live.cards.get(), live.speed.get(), live.engine.get()]);
      const cards = live.cards.peek();
      return send(res, 200, {
        version: __CLI_VERSION__,
        models: sources.map((s) => s.name),
        cards: cards && { count: cards.value.length, readAt: cards.readAt },
        speed: live.speed.peek(),
        engine: { checked: compatJson.engines.find((e) => e.engine === 'vllm')?.version, checkedOn: compatJson.checkedOn, latest: live.engine.peek()?.value },
      });
    }
  }
  if (url.pathname === '/api/advise' || url.pathname === '/api/plan') {
    if (req.method !== 'POST') return send(res, 405, { error: 'use POST' });
    let body: unknown;
    try {
      body = JSON.parse(await readBody(req));
    } catch (e) {
      return send(res, (e as { status?: number }).status ?? 400, { error: (e as Error).message });
    }
    const cards = await fromLive('cards', live.cards.get());
    // The speed values are learned once at the start: the first answers wait for them.
    await live.speed.get().catch(() => undefined);
    const key = `${url.pathname} ${JSON.stringify(body)}`;
    if (url.pathname === '/api/advise') {
      const r = await once<AdviceResult>(key, () => advise(body, { sources, cards, plan: planning }));
      return r.ok ? send(res, 200, r.advice) : send(res, STATUS[r.problem], { problem: r.problem, error: r.detail });
    }
    const gpus = cards.map((c) => c.gpu);
    const [s] = sources as [ModelSource];
    const deps = { fetch: s.fetch, env: s.env, baseUrl: s.baseUrl, columns: 120, gpus, ...planning };
    const r = await once<PlanResult>(key, () => plan(body, deps, gpus));
    return r.ok ? send(res, 200, r.plan) : send(res, r.status, { error: r.message });
  }
  send(res, 404, { error: 'not found' });
}

const port = Number(env.PORT) || 8080;
createServer((req, res) => {
  handle(req, res).catch((e: unknown) => {
    if (e instanceof Unreachable) return send(res, 503, { problem: 'unreachable', error: e.message });
    console.error(e);
    if (!res.headersSent) send(res, 500, { error: 'internal error' });
  });
}).listen(port, () => {
  console.log(`${__CLI_NAME__} web service on :${port} (models from ${sources.map((s) => s.name).join(', then ')}; HF token ${token ? 'set' : 'not set'})`);
  // Read ahead, so that the first visitor does not wait for it.
  void Promise.allSettled([live.suggestions.get(), live.engine.get(), live.speed.get()]).then(async ([models, , speed]) => {
    console.log(`suggestions: ${models.status === 'fulfilled' ? 'read' : String(models.reason)}; speed: ${speed.status === 'fulfilled' ? (speed.value ? `${speed.value.points} runs, ${speed.value.cross ? `${speed.value.cross.points} to check on` : 'no second source'}, ${speed.value.accepted ? 'learned' : 'shipped values kept'}` : 'no measurements') : String(speed.reason)}`);
    // The headers of the models the page proposes, one model at a time.
    if (models.status !== 'fulfilled') return;
    const cards = await live.cards.get();
    for (const size of SIZES) {
      const first = models.value.sizes[size][0];
      if (first) await limited(() => advise({ model: first.id, people: 1 }, { sources, cards, plan: planning }));
    }
    console.log('proposed models read');
  }).catch((e: unknown) => {
    console.error(`reading ahead stopped: ${String(e)}`);
  });
});
