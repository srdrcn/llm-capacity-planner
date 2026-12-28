/**
 * The web service end to end: the bundle `node scripts/build-server.mjs` makes, started as its container starts it,
 * with a hub on this computer and no way out to the network. Its answers are tested in test/web; here only what the
 * entry adds: the page, the probe, the thread that computes, and what goes into the bundle.
 */
import { spawn, spawnSync, type ChildProcess } from 'node:child_process';
import { readdirSync, readFileSync, statSync } from 'node:fs';
import { createServer, type Server } from 'node:http';
import type { AddressInfo } from 'node:net';
import path from 'node:path';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { tempFolder } from '../helpers/catalog';

const home = tempFolder('server-e2e-');
const bundle = path.join(home.dir, 'app');
const listed = [{ id: 'a/Some-8B', downloads: 9000, createdAt: new Date().toISOString(), cardData: { license: 'mit' } }];
let hub: Server;
let child: ChildProcess;
let base = '';

const port = (s: Server) => (s.address() as AddressInfo).port;
const listen = (s: Server) => new Promise<void>((done) => s.listen(0, '127.0.0.1', done));

beforeAll(async () => {
  const r = spawnSync(process.execPath, [path.join('scripts', 'build-server.mjs')], { encoding: 'utf8', env: { ...process.env, OUT_DIR: bundle } });
  expect(r.status, `${r.stdout}\n${r.stderr}`).toBe(0);
  hub = createServer((_req, res) => res.end(JSON.stringify(listed)));
  // A free port for the service: taken and given back.
  const spare = createServer();
  await Promise.all([listen(hub), listen(spare)]);
  const free = port(spare);
  await new Promise((done) => spare.close(done));
  base = `http://127.0.0.1:${free}`;
  const env = { ...process.env, PORT: String(free), MODEL_SOURCES: 'huggingface', HF_ENDPOINT: `http://127.0.0.1:${port(hub)}`, HTTPS_PROXY: 'http://127.0.0.1:9', https_proxy: 'http://127.0.0.1:9', HTTP_PROXY: '', http_proxy: '', NODE_USE_ENV_PROXY: '1', XDG_CACHE_HOME: home.dir };
  child = spawn(process.execPath, [path.join(bundle, 'server.mjs')], { env, stdio: ['ignore', 'pipe', 'inherit'] });
  await new Promise<void>((started, failed) => {
    child.stdout?.on('data', (d) => String(d).includes('web service on') && started());
    child.on('exit', (code) => failed(new Error(`the service stopped (${code})`)));
  });
}, 60_000);
afterAll(() => {
  child.removeAllListeners('exit');
  child.kill();
  hub.close();
  home.cleanup();
});

describe('the web service', () => {
  it('serves the page and the probe itself, and the answers from its other thread', async () => {
    const page = await fetch(base);
    expect(page.headers.get('content-type')).toMatch(/^text\/html/);
    expect(await page.text()).toContain('Kaç GPU gerekir?');
    expect(await (await fetch(`${base}/healthz`)).json()).toEqual({ ok: true });
    const models = await fetch(`${base}/api/models?q=some`);
    expect(models.status).toBe(200);
    expect(await models.json()).toMatchObject({ source: 'Hugging Face', models: [{ id: 'a/Some-8B', paramsB: 8 }] });
    // The tables of cards are out of reach: said, not replaced by a copy.
    const cards = await fetch(`${base}/api/gpus`);
    expect(cards.status).toBe(503);
    expect(await cards.json()).toMatchObject({ problem: 'unreachable' });
    expect((await fetch(`${base}/nothing`)).status).toBe(404);
    expect((await fetch(`${base}/api/advise`, { method: 'POST', body: 'x'.repeat(17 * 1024) })).status).toBe(413);
  });

  it('the thread that answers the probe carries neither the planner nor its data', () => {
    const files = readdirSync(bundle).filter((f) => f.endsWith('.mjs'));
    const size = (f: string) => statSync(path.join(bundle, f)).size;
    expect(size('server.mjs')).toBeLessThan(200_000);
    const service = files.find((f) => f.startsWith('service-')) as string;
    expect(size(service)).toBeLessThan(4_000_000);
    expect(readFileSync(path.join(bundle, 'server.mjs'), 'utf8')).toContain(service);
  });
});
