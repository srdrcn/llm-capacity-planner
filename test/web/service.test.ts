import { afterAll, beforeEach, describe, expect, it } from 'vitest';
import accuracy from '../../data/accuracy.json';
import { PIN_URL } from '../../src/kernels/package';
import { ENGINE_URL } from '../../src/web/live';
import type { ModelAnswer } from '../../src/web/model';
import { service, type ServiceDeps } from '../../src/web/service';
import { fakeHub, HUB, qwenRepo } from '../cli/fixtures';
import { tempFolder } from '../helpers/catalog';
import { aisim } from '../helpers/dataset';
import { KERNELS, outside } from '../helpers/live';

const tmp = tempFolder('service-');
afterAll(tmp.cleanup);

const Q = 'Qwen/Qwen3-8B';
const listed = [{ id: Q, downloads: 190_000, createdAt: '2026-12-01T00:00:00Z', safetensors: { total: 8.2e9 }, cardData: { license: 'apache-2.0' } }];
/** A listed model the hub has no config.json of. */
let native: typeof listed;
/** Addresses that do not answer. */
let down: RegExp | undefined;
let asked: string[];
/** The hub answers when this is done. */
let hold: Promise<void> | undefined;
let atOnce: { now: number; most: number };

/** The outside world, with a hub that has one model. */
const get = (async (input: string, init?: RequestInit) => {
  const url = String(input);
  if (down?.test(url)) throw new Error('no route');
  if (!url.startsWith(HUB)) return outside(aisim({}, {}, KERNELS.revision), asked)(input, init);
  asked.push(url);
  atOnce.most = Math.max(atOnce.most, ++atOnce.now);
  await hold;
  atOnce.now--;
  return fakeHub({ [Q]: qwenRepo(), 'Mistral/Native-9B': { ...qwenRepo(), configStatus: 404 }, ...Object.fromEntries(['a', 'b', 'c', 'd'].map((x) => [`Lab/${x}-9B`, { ...qwenRepo(), status: 500 }])) }, [...listed, ...native])(url, init);
}) as unknown as typeof fetch;

let folder = 0;
const START = Date.parse('2026-12-27');
const make = (over: Partial<ServiceDeps> = {}, env: Record<string, string> = {}) =>
  service({ env: { MODEL_SOURCES: 'huggingface', HF_ENDPOINT: HUB, HF_TOKEN: 'hf_test', XDG_CACHE_HOME: `${tmp.dir}/${++folder}`, ...env }, fetch: get, platform: 'linux', now: () => START, ...over });
const model = (id: string) => `/api/model?id=${encodeURIComponent(id)}`;
const plan = (over = {}) => JSON.stringify({ model: Q, tokens: '8k', ...over });

beforeEach(() => {
  asked = [];
  native = [];
  down = undefined;
  hold = undefined;
  atOnce = { now: 0, most: 0 };
});

describe('service', () => {
  it('answers what the page asks: models, search, cards, a model on every card, memory plan, status', async () => {
    const s = make();
    expect(s.sources).toEqual(['Hugging Face']);
    expect(await s.answer('GET', '/api/models')).toMatchObject({ status: 200, body: { sources: ['Hugging Face'], tried: false, downloaded: [{ id: Q }], newest: [{ id: Q }] } });
    expect(await s.answer('GET', '/api/models?q=qwen')).toMatchObject({ status: 200, body: { models: [{ id: Q, paramsB: 8 }] } });
    const cards = (await s.answer('GET', '/api/gpus')).body as unknown[];
    expect(cards.length).toBeGreaterThan(5);
    const answer = await s.answer('GET', model(` ${Q} `));
    expect(answer).toMatchObject({ status: 200, body: { model: { id: Q, listed: { version: '9.9.9', known: true } }, kernels: { engine: KERNELS.engine } } });
    expect((answer.body as ModelAnswer).cards).toHaveLength(cards.length);
    expect(await s.answer('POST', '/api/plan', plan())).toMatchObject({ status: 200, body: { model: { repo: Q } } });
    expect(await s.answer('GET', '/api/status')).toEqual({
      status: 200,
      body: {
        version: __CLI_VERSION__,
        models: ['Hugging Face'],
        cards: { count: cards.length, readAt: '2026-12-27T00:00:00.000Z' },
        kernels: { engine: KERNELS.engine, published: KERNELS.published },
        accuracy,
        engine: { checked: expect.any(String) as string, checkedOn: expect.any(String) as string, latest: '9.9.9' },
      },
    });
  });

  it('says what is wrong with a request, a model or a source', async () => {
    const s = make();
    expect(await s.answer('GET', '/api/model')).toMatchObject({ status: 400, body: { problem: 'bad-request' } });
    expect(await s.answer('GET', model('a/none'))).toMatchObject({ status: 404, body: { problem: 'not-found', error: 'Hugging Face: a/none' } });
    expect(await s.answer('POST', '/api/plan', '{')).toMatchObject({ status: 400 });
    expect(await s.answer('POST', '/api/plan')).toMatchObject({ status: 400 });
    expect(await s.answer('POST', '/api/plan', '{"model":""}')).toMatchObject({ status: 400 });
    expect(await s.answer('GET', '/api/plan')).toMatchObject({ status: 405 });
    expect(await s.answer('POST', '/api/gpus')).toMatchObject({ status: 404 });
    expect(await s.answer('GET', '/api/nothing')).toMatchObject({ status: 404 });
    down = /./;
    // On the clock of the machine when none is given.
    const cut = make({ now: undefined });
    expect(await cut.answer('GET', '/api/gpus')).toMatchObject({ status: 503, body: { problem: 'unreachable', error: 'cards: no route' } });
    for (const url of ['/api/models', '/api/models?q=qwen', model(Q)]) expect(await cut.answer('GET', url), url).toMatchObject({ status: 503, body: { problem: 'unreachable' } });
    expect(await cut.answer('POST', '/api/plan', plan())).toMatchObject({ status: 503 });
    expect((await cut.answer('GET', '/api/status')).body).toMatchObject({ cards: undefined, engine: { latest: undefined }, accuracy });
  });

  it('an engine whose release cannot be read does not stop an answer', async () => {
    down = new RegExp(ENGINE_URL);
    const r = await make().answer('GET', model(Q));
    expect(r.status).toBe(200);
    expect((r.body as ModelAnswer).model).not.toHaveProperty('listed');
  });

  it('a fault of its own is not dressed up as a source that does not answer', async () => {
    await expect(make().answer('GET', 'http://[')).rejects.toThrow();
  });

  it('works a question out once an hour, for everyone who asks it, and forgets failures', async () => {
    let now = START;
    const s = make({ now: () => now });
    const reads = () => asked.filter((u) => u.includes('config.json')).length;
    const [a, b] = await Promise.all([s.answer('GET', model(Q)), s.answer('GET', model(Q))]);
    expect(a).toEqual(b);
    const once = reads();
    expect(once).toBeGreaterThan(0);
    await s.answer('GET', model(Q));
    expect(reads()).toBe(once);
    const located = () => asked.filter((u) => u === `${HUB}/api/models/${Q}`).length;
    const before = located();
    // Past its hour it is worked out again (the model's files are still in the disk cache).
    now += 60 * 60 * 1000;
    expect(await s.answer('GET', model(Q))).toEqual(a);
    expect(located()).toBeGreaterThan(before);
    await s.answer('GET', model('a/none'));
    const failed = asked.length;
    await s.answer('GET', model('a/none'));
    expect(asked.length).toBeGreaterThan(failed);
  });

  it('works out a few at a time, and keeps the last answers only', async () => {
    const s = make({}, { PLAN_CONCURRENCY: '2' });
    await s.answer('GET', '/api/gpus');
    await s.answer('GET', '/api/status');
    let free = (): void => undefined;
    hold = new Promise((r) => (free = r));
    atOnce = { now: 0, most: 0 };
    // Sixty models nobody has: each asks the hub twice (the model, its FP8 version).
    const many = Array.from({ length: 60 }, (_, i) => s.answer('GET', model(`a/none-${i}`)));
    const last = s.answer('GET', model(Q));
    setTimeout(() => free(), 20);
    // One dropped to make room is still answered to who asked it.
    expect((await Promise.all(many)).every((r) => r.status === 404)).toBe(true);
    expect((await last).status).toBe(200);
    expect(atOnce.most).toBeLessThanOrEqual(4);
  });
});

describe('readAhead', () => {
  const said = async (): Promise<string[]> => {
    const lines: string[] = [];
    await make().readAhead((t) => lines.push(t));
    return lines;
  };

  it('reads the listings and the models proposed, and says how it went', async () => {
    expect(await said()).toEqual(['suggestions: read', 'proposed models read']);
    expect(asked.some((u) => u.includes('config.json'))).toBe(true);
  });

  it('does not try a model whose files it cannot read', async () => {
    native = [{ ...(listed[0] as (typeof listed)[0]), id: 'Mistral/Native-9B', downloads: 150_000 }];
    const s = make();
    await s.readAhead(() => undefined);
    expect((await s.answer('GET', '/api/models')).body).toMatchObject({ downloaded: [{ id: Q }, { id: 'Mistral/Native-9B', unreadable: true }] });
    expect(asked.filter((u) => u.includes('Native-9B'))).toEqual([`${HUB}/Mistral/Native-9B/resolve/main/config.json`]);
  });

  it('goes on when the cards cannot be read', async () => {
    down = /jsdelivr|unpkg/;
    expect(await said()).toEqual(['suggestions: read', 'proposed models read']);
    expect(asked.some((u) => u.includes('/api/models/'))).toBe(false);
  });

  it('reads the listings again within the hour when some did not come', async () => {
    let now = START;
    const s = make({ now: () => now });
    const listings = async () => {
      await s.answer('GET', '/api/models');
      return asked.filter((u) => u.includes('/api/models?')).length;
    };
    down = /trendingScore/;
    expect((await s.answer('GET', '/api/models')).body).toMatchObject({ partly: ['Hugging Face'], downloaded: [{ id: Q }] });
    down = undefined;
    const first = await listings();
    now += 3_600_000;
    const second = await listings();
    expect(second).toBeGreaterThan(first);
    now += 3_600_000;
    expect(await listings()).toBe(second);
  });

  it('stops at the listings when they cannot be read', async () => {
    down = /api\/models\?/;
    expect(await said()).toEqual(['suggestions: Error: no route']);
    expect(asked.some((u) => u.includes('config.json'))).toBe(false);
  });
});

describe('upkeep', () => {
  const looked = () => asked.filter((u) => u === PIN_URL).length;

  it('is done when nobody has asked anything for a minute, until nothing is due', async () => {
    let now = START;
    const s = make({ now: () => now });
    await s.upkeep();
    expect(looked()).toBe(0);
    now += 60_000;
    await s.upkeep();
    expect(looked()).toBe(1);
    // Done for the day.
    now += 60_000;
    await s.upkeep();
    expect(looked()).toBe(1);
    now += 24 * 60 * 60 * 1000;
    await s.answer('GET', '/api/nothing');
    await s.upkeep();
    expect(looked()).toBe(1);
    now += 60_000;
    await s.upkeep();
    expect(looked()).toBe(2);
  });

  it('works out the proposed models beyond the first of each list, again when their files are due', async () => {
    let now = START;
    const s = make({ now: () => now });
    const ids = ['a', 'b', 'c', 'd'].map((x) => `Lab/${x}-9B`);
    native = ids.map((id, i) => ({ ...(listed[0] as (typeof listed)[0]), id, downloads: 180_000 - i }));
    await s.readAhead(() => undefined);
    const tried = () => ids.map((id) => asked.filter((u) => u.includes(`/api/models/${id}`)).length);
    expect(tried().map((n) => n > 0)).toEqual([true, true, false, false]);
    now += 60_000;
    await s.upkeep();
    expect(tried().map((n) => n > 0)).toEqual([true, true, true, true]);
    // Those that failed are tried again after ten minutes, not before.
    const then = tried();
    await s.upkeep();
    expect(tried()).toEqual(then);
    now += 600_000;
    await s.upkeep();
    expect(tried().every((n, i) => n > (then[i] as number))).toBe(true);
    // Somebody asks: the rest waits.
    now += 600_000;
    const last = tried();
    await s.answer('GET', '/api/nothing');
    await s.upkeep();
    expect(tried()).toEqual(last);
  });

  it('waits while an answer is being worked out', async () => {
    let now = START;
    const s = make({ now: () => now });
    await s.answer('GET', '/api/gpus');
    let free = (): void => undefined;
    hold = new Promise((r) => (free = r));
    const answer = s.answer('GET', model(Q));
    await new Promise((r) => setTimeout(r, 5));
    now += 60_000;
    await s.upkeep();
    expect(looked()).toBe(0);
    free();
    await answer;
    await s.upkeep();
    expect(looked()).toBe(1);
  });
});
