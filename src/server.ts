/**
 * Entry of the web service: `node out/server/server.mjs` (scripts/build-server.mjs), the page and its JSON API.
 *
 *   GET  /              the page (src/web/index.html)
 *   GET  /healthz       liveness / readiness
 *   *    /api/...       src/web/service.ts
 *
 * Models, cards and prices are all read live (src/web/live.ts): the service ships no list of its own. Like main.ts this only wires the process (port, environment, network, threads) into src/web, which the tests
 * cover. This thread only speaks HTTP; the answers are computed on a second one, which may take seconds on a small
 * machine without holding the page or the probe, and is started again if it ever stops.
 *
 * Environment: PORT (8080), MODEL_SOURCES (modelscope,huggingface), HF_TOKEN, HF_ENDPOINT, HTTPS_PROXY / NO_PROXY,
 * XDG_CACHE_HOME (where model headers are kept for a few hours), PLAN_CONCURRENCY (4 plans at once).
 */
import { spawnSync } from 'node:child_process';
import { createServer, type IncomingMessage, type ServerResponse } from 'node:http';
import { isMainThread, parentPort, Worker, type MessagePort } from 'node:worker_threads';
import { gzipSync } from 'node:zlib';
import page from './web/index.html';

const { env } = process;

interface Question {
  id: number;
  method: string;
  url: string;
  body: string;
}
type Answer = { id: number; status: number; text: string } | { log: string };

/** The computing thread: the only one that loads the planner and its data. */
async function compute(port: MessagePort): Promise<void> {
  const { service } = await import('./web/service');
  /** Every request gives up after a while: a site that hangs must not hold the page. */
  const get: typeof fetch = (input, init) => fetch(input, { ...init, signal: AbortSignal.timeout(30_000) });
  const s = service({ env, fetch: get, platform: process.platform });
  const say = (log: string) => port.postMessage({ log } satisfies Answer);
  port.on('message', (q: Question) => {
    s.answer(q.method, q.url, q.body).then(
      (r) => port.postMessage({ id: q.id, status: r.status, text: JSON.stringify(r.body) } satisfies Answer),
      (e: unknown) => {
        console.error(e);
        port.postMessage({ id: q.id, status: 500, text: '{"error":"internal error"}' } satisfies Answer);
      },
    );
  });
  say(`models from ${s.sources.join(', then ')}`);
  await s.readAhead(say).catch((e: unknown) => say(`reading ahead stopped: ${String(e)}`));
  // One turn after the other, never two at once.
  const upkeep = () => void s.upkeep().catch((e: unknown) => say(`upkeep: ${String(e)}`)).finally(() => setTimeout(upkeep, 30_000));
  upkeep();
}

/** Asks the computing thread, which is started again when it stops; its open questions are then answered as failed. */
function answers(): (q: Omit<Question, 'id'>) => Promise<{ status: number; text: string }> {
  const open = new Map<number, (a: { status: number; text: string }) => void>();
  let id = 0;
  let worker: Worker;
  const start = () => {
    worker = new Worker(new URL(import.meta.url));
    worker.on('message', (a: Answer) => {
      if ('log' in a) return console.log(a.log);
      open.get(a.id)?.(a);
      open.delete(a.id);
    });
    worker.on('error', (e) => console.error(e));
    worker.on('exit', (code) => {
      console.error(`the computing thread stopped (${code}); starting it again`);
      for (const done of open.values()) done({ status: 500, text: '{"error":"internal error"}' });
      open.clear();
      setTimeout(start, 1000);
    });
  };
  start();
  return (q) =>
    new Promise((done) => {
      open.set(++id, done);
      worker.postMessage({ id, ...q } satisfies Question);
    });
}

/** Smaller answers are sent as they are. */
const WORTH_PACKING = 2048;

function send(req: IncomingMessage, res: ServerResponse, status: number, text: string, type = 'application/json; charset=utf-8'): void {
  const packed = text.length >= WORTH_PACKING && /\bgzip\b/.test(String(req.headers['accept-encoding']));
  res.writeHead(status, { 'content-type': type, 'cache-control': 'no-store', 'x-content-type-options': 'nosniff', vary: 'accept-encoding', ...(packed ? { 'content-encoding': 'gzip' } : {}) });
  res.end(packed ? gzipSync(text) : text);
}

/** The body as text; undefined when it is too large to be a question. */
async function readBody(req: IncomingMessage, limit = 16 * 1024): Promise<string | undefined> {
  let size = 0;
  const chunks: Buffer[] = [];
  for await (const chunk of req) {
    size += (chunk as Buffer).length;
    if (size > limit) return undefined;
    chunks.push(chunk as Buffer);
  }
  return Buffer.concat(chunks).toString('utf8');
}

function serve(): void {
  const ask = answers();
  const handle = async (req: IncomingMessage, res: ServerResponse): Promise<void> => {
    const url = req.url ?? '/';
    const path = url.split('?')[0];
    if (path === '/healthz') return send(req, res, 200, '{"ok":true}');
    if (req.method === 'GET' && (path === '/' || path === '/index.html')) return send(req, res, 200, page, 'text/html; charset=utf-8');
    const body = await readBody(req);
    if (body === undefined) return send(req, res, 413, '{"error":"request body too large"}');
    const a = await ask({ method: req.method ?? 'GET', url, body });
    send(req, res, a.status, a.text);
  };
  const port = Number(env.PORT) || 8080;
  createServer((req, res) => {
    handle(req, res).catch((e: unknown) => {
      console.error(e);
      if (!res.headersSent) send(req, res, 500, '{"error":"internal error"}');
    });
  }).listen(port, () => console.log(`${__CLI_NAME__} web service on :${port}`));
}

if (!isMainThread) await compute(parentPort as MessagePort);
// Node's fetch honours HTTPS_PROXY only with NODE_USE_ENV_PROXY=1, set before Node starts (as main.ts does).
else if ((env.HTTPS_PROXY || env.https_proxy || env.HTTP_PROXY || env.http_proxy) && env.NODE_USE_ENV_PROXY !== '1') {
  process.exit(spawnSync(process.execPath, process.argv.slice(1), { stdio: 'inherit', env: { ...env, NODE_USE_ENV_PROXY: '1' } }).status ?? 1);
} else serve();
