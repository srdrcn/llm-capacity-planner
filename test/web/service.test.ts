import { readFileSync } from 'node:fs';
import { afterAll, afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { SPECS_URL } from '../../src/web/cards';
import { ENGINE_URL } from '../../src/web/live';
import { service, type ServiceDeps } from '../../src/web/service';
import type { SpeedPoint } from '../../src/web/speed';
import { useLearnedSpeed } from '../../src/planner/calibration';
import { fakeHub, qwenRepo } from '../cli/fixtures';
import { tempFolder } from '../helpers/catalog';

const speed = vi.hoisted(() => ({ points: [] as unknown[], cross: false, accepted: false, fails: false }));
vi.mock('../../src/web/speed', () => ({
  livePoints: () => (speed.fails ? Promise.reject(new Error('no route')) : Promise.resolve(speed.points)),
  crossPoints: () => Promise.resolve([]),
  learn: (p: SpeedPoint[]) => ({ check: { accepted: speed.accepted, points: p.length, models: [], before: 0, after: 0, slower: 0, ...(speed.cross ? { cross: { points: 7, models: [], before: 0, after: 0 } } : {}) } }),
}));

const tmp = tempFolder('service-');
afterAll(tmp.cleanup);
afterEach(() => useLearnedSpeed(undefined));

const HUB = 'https://hub.test';
const Q = 'Qwen/Qwen3-8B';
const listed = [{ id: Q, downloads: 9000, createdAt: '2026-12-01T00:00:00Z', safetensors: { total: 8.2e9 }, cardData: { license: 'apache-2.0' } }];
let down: RegExp | undefined;
let asked: string[];
let hold: Promise<void> | undefined;

/** The outside world: a hub with one model, the two card tables and the engine's release. */
const get = (async (input: string, init?: RequestInit) => {
  const url = String(input);
  asked.push(url);
  if (down?.test(url)) throw new Error('no route');
  if (url.startsWith(`${HUB}/api/models?`)) return new Response(JSON.stringify(listed));
  if (url.startsWith(HUB)) {
    await hold;
    return fakeHub({ [Q]: qwenRepo() })(url, init);
  }
  if (url === ENGINE_URL) return new Response('{"info":{"version":"9.9.9"}}');
  return new Response(readFileSync(url === SPECS_URL ? 'test/fixtures/cards/specs.csv' : 'test/fixtures/cards/skus.txt', 'utf8'));
}) as unknown as typeof fetch;

let folder = 0;
const make = (over: Partial<ServiceDeps> = {}, env: Record<string, string> = {}) =>
  service({ env: { MODEL_SOURCES: 'huggingface', HF_ENDPOINT: HUB, HF_TOKEN: 'hf_test', XDG_CACHE_HOME: `${tmp.dir}/${++folder}`, ...env }, fetch: get, platform: 'linux', now: () => Date.parse('2026-12-27'), ...over });
const advise = (over = {}) => JSON.stringify({ model: Q, people: 200, ...over });

beforeEach(() => {
  asked = [];
  down = undefined;
  hold = undefined;
  Object.assign(speed, { points: [], cross: false, accepted: false, fails: false });
});

describe('service', () => {
  it('answers what the page asks: models, search, cards, advice, memory plan, status', async () => {
    const s = make();
    expect(s.sources).toEqual(['Hugging Face']);
    expect(await s.answer('GET', '/api/models')).toMatchObject({ status: 200, body: { source: 'Hugging Face', sizes: { small: [{ id: Q }] } } });
    expect(await s.answer('GET', '/api/models?q=qwen')).toMatchObject({ status: 200, body: { models: [{ id: Q, paramsB: 8 }] } });
    expect((await s.answer('GET', '/api/gpus')).body).toHaveProperty('length');
    expect(await s.answer('POST', '/api/advise', advise())).toMatchObject({ status: 200, body: { model: { id: Q }, load: { peak: 35 } } });
    expect(await s.answer('POST', '/api/plan', JSON.stringify({ model: Q, tokens: '8k' }))).toMatchObject({ status: 200, body: { model: { repo: Q } } });
    expect(await s.answer('GET', '/api/status')).toMatchObject({ status: 200, body: { models: ['Hugging Face'], cards: { count: expect.any(Number) as number }, engine: { latest: '9.9.9' } } });
  });

  it('says what is wrong with a request, a model or a source', async () => {
    const s = make();
    expect(await s.answer('POST', '/api/advise', '{')).toMatchObject({ status: 400 });
    expect(await s.answer('POST', '/api/advise', '{}')).toMatchObject({ status: 400, body: { problem: 'bad-request' } });
    expect(await s.answer('POST', '/api/advise', advise({ model: 'a/none' }))).toMatchObject({ status: 404, body: { problem: 'not-found' } });
    expect(await s.answer('POST', '/api/plan', '{"model":""}')).toMatchObject({ status: 400 });
    expect(await s.answer('GET', '/api/advise')).toMatchObject({ status: 405 });
    expect(await s.answer('POST', '/api/gpus')).toMatchObject({ status: 404 });
    expect(await s.answer('GET', '/api/nothing')).toMatchObject({ status: 404 });
    down = /./;
    const cut = make({ now: undefined });
    expect(await cut.answer('GET', '/api/gpus')).toMatchObject({ status: 503, body: { problem: 'unreachable', error: 'cards: no route' } });
    expect(await cut.answer('GET', '/api/models')).toMatchObject({ status: 503 });
    expect(await cut.answer('POST', '/api/advise', advise())).toMatchObject({ status: 503 });
    expect(await cut.answer('GET', '/api/status')).toMatchObject({ status: 200, body: { cards: undefined } });
  });

  it('a fault of its own is not dressed up as a source that does not answer', async () => {
    const s = make();
    await expect(s.answer('GET', 'http://[')).rejects.toThrow();
    await s.answer('GET', '/api/gpus');
    speed.fails = true;
    // Speed measurements that cannot be read do not stop an answer.
    expect(await s.answer('POST', '/api/advise', advise())).toMatchObject({ status: 200 });
  });

  it('computes a question once an hour, for everyone who asks it, and forgets failures', async () => {
    let now = Date.parse('2026-12-27');
    const s = make({ now: () => now }, { PLAN_CONCURRENCY: '1' });
    const reads = () => asked.filter((u) => u.includes('config.json')).length;
    const [a, b] = await Promise.all([s.answer('POST', '/api/advise', advise()), s.answer('POST', '/api/advise', advise())]);
    expect(a).toEqual(b);
    const once = reads();
    expect(once).toBeGreaterThan(0);
    await s.answer('POST', '/api/advise', advise());
    expect(reads()).toBe(once);
    // Past its hour it is computed again (the model's files are still in the disk cache).
    now += 60 * 60 * 1000;
    expect(await s.answer('POST', '/api/advise', advise())).toEqual(a);
    const before = asked.length;
    await s.answer('POST', '/api/advise', advise({ model: 'a/none' }));
    const failed = asked.length;
    expect(failed).toBeGreaterThan(before);
    await s.answer('POST', '/api/advise', advise({ model: 'a/none' }));
    expect(asked.length).toBeGreaterThan(failed);
  });

  it('runs a few plans at a time and keeps the last answers only', async () => {
    let free = (): void => undefined;
    hold = new Promise((r) => (free = r));
    const s = make({}, { PLAN_CONCURRENCY: '2' });
    const many = Array.from({ length: 205 }, (_, i) => s.answer('POST', '/api/advise', advise({ people: i + 1, model: i < 4 ? Q : 'a/none' })));
    // A question dropped to make room is still answered to who asked it.
    setTimeout(() => free(), 20);
    const statuses = (await Promise.all(many)).map((r) => r.status);
    expect(statuses.filter((x) => x === 200)).toHaveLength(4);
    expect(statuses.filter((x) => x === 404)).toHaveLength(201);
  });
});

describe('readAhead', () => {
  const said = async (env: Record<string, string> = {}): Promise<string[]> => {
    const lines: string[] = [];
    await make({}, env).readAhead((t) => lines.push(t));
    return lines;
  };

  it('reads the listings, the measurements and the models proposed, and says how it went', async () => {
    expect(await said()).toEqual(['suggestions: read; speed: no measurements', 'proposed models read']);
    expect(asked.some((u) => u.includes('config.json'))).toBe(true);
    speed.points = [{}, {}];
    expect((await said())[0]).toBe('suggestions: read; speed: 2 runs, no second source, shipped values kept');
    Object.assign(speed, { cross: true, accepted: true });
    expect((await said())[0]).toBe('suggestions: read; speed: 2 runs, 7 to check on, learned');
  });

  it('stops at the listings when they cannot be read', async () => {
    down = /api\/models\?/;
    speed.fails = true;
    expect(await said()).toEqual(['suggestions: Error: no route; speed: Error: no route']);
  });
});
