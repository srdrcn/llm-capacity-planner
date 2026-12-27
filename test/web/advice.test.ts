import { readFileSync } from 'node:fs';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { advise, adviceRequestSchema, loadOf, recommend, type Advice } from '../../src/web/advice';
import { joinCards } from '../../src/web/cards';
import type { ModelSource } from '../../src/web/sources';
import { figuresSchema, type Figures } from '../../src/cli/figures';
import { fakeHub, qwenRepo, type FakeRepo } from '../cli/fixtures';
import { tempFolder } from '../helpers/catalog';

const tmp = tempFolder('advice-');
afterAll(tmp.cleanup);
const cards = joinCards(readFileSync('test/fixtures/cards/skus.txt', 'utf8'), readFileSync('test/fixtures/cards/specs.csv', 'utf8'));

let sites = 0;
/** A site with some repos; `at` gives where a name is found, `failing` what every request answers instead. */
function site(repos: Record<string, FakeRepo>, over: Partial<ModelSource> = {}): ModelSource {
  return {
    id: 'modelscope',
    name: 'Site',
    baseUrl: `https://site-${++sites}.test`,
    fetch: fakeHub(repos),
    env: {},
    locate: (r) => Promise.resolve(repos[r] ? r : undefined),
    list: () => Promise.resolve([]),
    page: (r) => `https://site.test/${r}`,
    ...over,
  };
}
const ask = (body: unknown, ...sources: ModelSource[]) => advise(body, { sources, cards, plan: { cacheDir: tmp.dir, platform: 'linux', localGpu: () => Promise.resolve(undefined) } });
const good = async (body: unknown, ...sources: ModelSource[]): Promise<Advice> => {
  const r = await ask(body, ...sources);
  if (!r.ok) throw new Error(`${r.problem}: ${r.detail}`);
  return r.advice;
};
const Q = 'Qwen/Qwen3-8B';
const request = (over = {}) => adviceRequestSchema.parse({ model: Q, people: 200, ...over });

describe('loadOf', () => {
  it('turns people into requests at once', () => {
    const l = loadOf(request());
    // 200 people × 6 an hour, each 1500 / 20 + 2 seconds.
    expect(l).toMatchObject({ answerS: 77, maxTokens: 32_000, promptTokens: 4000 });
    expect(l.average).toBeCloseTo((200 * 6 * 77) / 3600);
    expect(l.peak).toBe(35);
  });

  it('never more requests than people, at least one, and a prompt within the limit', () => {
    expect(loadOf(request({ people: 3, perHour: 1000 }))).toMatchObject({ average: 3, peak: 3 });
    expect(loadOf(request({ people: 1, perHour: 0.1 })).peak).toBe(1);
    expect(loadOf(request({ purpose: 'code', maxTokens: 8000, answerTokens: 100, cachedPct: 0, tokS: 50 }))).toMatchObject({ promptTokens: 8000, answerS: 4, cachedPct: 0 });
    expect(loadOf(request({ promptTokens: 10 })).promptTokens).toBe(10);
  });
});

describe('advise', () => {
  let a: Advice;
  beforeAll(async () => {
    a = await good({ model: Q, people: 200 }, site({ [Q]: qwenRepo() }));
  });

  it('recommends the cheapest card that serves the load, and says why', () => {
    const b = a.best!;
    expect(a.model).toMatchObject({ id: Q, asked: Q, source: 'Site', page: `https://site.test/${Q}`, engine: 'vLLM', format: 'BF16', maxTokens: 40_960 });
    expect(a.options[0]).toBe(b);
    expect(a.cardMissing).toBe(false);
    expect(b.copies * b.atOnce).toBeGreaterThanOrEqual(a.load.peak);
    expect(b.gpus).toBe(b.copies * b.perCopy);
    expect(b.priceUsd).toBe(b.gpus * b.priceEachUsd);
    expect(b.spare.gpus).toBe(b.gpus + b.perCopy);
    expect(b.worst!.gpus).toBeGreaterThanOrEqual(b.gpus);
    // The four parts are the card.
    const m = b.memory;
    expect(m.weights + m.working + m.talks + m.kept).toBeCloseTo(m.card, 6);
    expect(m.weights).toBeCloseTo(15.3, 0);
    // One line a card, only cards proposed.
    expect(new Set(a.options.map((o) => o.cardId)).size).toBe(a.options.length);
    expect(a.options.map((o) => o.card)).not.toContain('RTX 4090');
  });

  it('more people never need fewer cards', async () => {
    const more = await good({ model: Q, people: 20_000 }, site({ [Q]: qwenRepo() }));
    for (const o of more.options) expect(o.gpus).toBeGreaterThanOrEqual(a.options.find((x) => x.cardId === o.cardId)?.gpus ?? 0);
  });

  it('answers for the card the user has, and says when it cannot', async () => {
    const own = await good({ model: Q, people: 5, card: 'rtx-4090@8.9' }, site({ [Q]: qwenRepo() }));
    expect(own.best!.card).toBe('RTX 4090');
    const none = await good({ model: Q, people: 5, card: 'gone@8.9' }, site({ [Q]: qwenRepo() }));
    expect(none).toMatchObject({ cardMissing: true, best: { cardId: none.options[0]!.cardId } });
  });

  it('plans a model at its own limit when it is shorter than asked', async () => {
    const r = await good({ model: Q, people: 5, purpose: 'code' }, site({ [Q]: qwenRepo() }));
    expect(r.load.maxTokens).toBe(128_000);
    expect(r.best).toBeDefined();
  });

  it('plans a model that does not say its limit at the length asked', async () => {
    const repo = qwenRepo();
    const { max_position_embeddings: _limit, ...config } = repo.configs[''] as Record<string, unknown>;
    const b = await good({ model: Q, people: 5 }, site({ [Q]: { ...repo, configs: { '': config } } }));
    expect(b.model.maxTokens).toBeUndefined();
    expect(b.best).toBeDefined();
  });

  it("takes the publisher's own FP8 version, under whichever account it is", async () => {
    const both: Record<string, FakeRepo> = { [Q]: qwenRepo(), [`${Q}-FP8`]: qwenRepo() };
    expect((await good({ model: Q, people: 5 }, site(both))).model).toMatchObject({ id: `${Q}-FP8`, asked: Q });
    const moved = site(both, { locate: (r) => Promise.resolve(both[r.replace('lab/', 'Qwen/')] ? r.replace('lab/', 'Qwen/') : undefined) });
    expect((await good({ model: 'lab/Qwen3-8B', people: 5 }, moved)).model.id).toBe(`${Q}-FP8`);
    // Another account's FP8 is not the publisher's; a failure to look is not one either.
    const foreign = site(both, { locate: (r) => Promise.resolve(r.endsWith('FP8') ? 'someone/Qwen3-8B-FP8' : r) });
    expect((await good({ model: Q, people: 5 }, foreign)).model.id).toBe(Q);
    const shaky = site(both, { locate: (r) => (r.endsWith('FP8') ? Promise.reject(new Error('busy')) : Promise.resolve(r)) });
    expect((await good({ model: Q, people: 5 }, shaky)).model.id).toBe(Q);
    expect((await good({ model: `${Q}-FP8`, people: 5 }, site(both))).model.id).toBe(`${Q}-FP8`);
  });

  it('asks the next site, and tells the most useful reason when none has the model', async () => {
    const cut = site({}, { locate: () => Promise.reject(new Error('no route')) });
    expect((await good({ model: Q, people: 5 }, cut, site({}), site({ [Q]: qwenRepo() }))).best).toBeDefined();
    expect(await ask({ model: Q, people: 5 }, cut)).toMatchObject({ ok: false, problem: 'unreachable', detail: 'Site: no route' });
    // It may be on the site that did not answer: not said to be missing.
    expect(await ask({ model: Q, people: 5 }, site({}), cut)).toMatchObject({ ok: false, problem: 'unreachable' });
    expect(await ask({ model: Q, people: 5 }, site({}))).toMatchObject({ ok: false, problem: 'not-found' });
    const gated = site({ [Q]: { ...qwenRepo(), configStatus: 403 } });
    expect(await ask({ model: Q, people: 5 }, gated)).toMatchObject({ ok: false, problem: 'gated' });
    const gguf = site({ [Q]: { files: [{ path: 'm.gguf', size: 5 }], configs: {} } });
    expect(await ask({ model: Q, people: 5 }, gguf)).toMatchObject({ ok: false, problem: 'unreadable' });
    const vanished = site({}, { locate: (r) => Promise.resolve(r) });
    expect(await ask({ model: 'a/b-FP8', people: 5 }, vanished)).toMatchObject({ ok: false, problem: 'not-found' });
    const busy = site({}, { locate: (r) => Promise.resolve(r), fetch: () => Promise.resolve(new Response('', { status: 503 })) });
    expect(await ask({ model: 'a/c-FP8', people: 5 }, busy)).toMatchObject({ ok: false, problem: 'unreachable' });
    const broken = site({}, { locate: (r) => Promise.resolve(r), fetch: () => Promise.reject(new Error('reset')) });
    expect(await ask({ model: 'a/d-FP8', people: 5 }, broken)).toMatchObject({ ok: false, problem: 'unreachable' });
  });

  it('refuses a request it cannot read, with the field at fault', async () => {
    expect(await ask({ model: 'x', people: 0 })).toMatchObject({ ok: false, problem: 'bad-request', detail: expect.stringMatching(/^model: .*; people: /) });
    expect(await ask(null)).toMatchObject({ problem: 'bad-request', detail: expect.stringMatching(/^body: /) });
    for (const model of ['../..', 'a/..', './b', 'a/b/c', 'a b/c']) expect(await ask({ model, people: 1 }), model).toMatchObject({ problem: 'bad-request' });
  });
});

describe('recommend', () => {
  const h200 = cards.find((c) => c.gpu.name === 'H200')!;
  const b200 = cards.find((c) => c.gpu.name === 'B200')!;
  const range = { value: 1, min: 1, max: 1 };
  const base = {
    gpuId: h200.gpu.id,
    count: 1,
    replicas: 1,
    verdict: 'fits',
    cardGiB: 100,
    engineGiB: { ...range, value: 90, min: 90, max: 90 },
    weights: { ...range, value: 50 },
    fixed: { ...range, max: 10 },
    single: range,
    wait: range,
    compat: { status: 'ok', notes: [] as string[] },
    requests: { likely: 10, guaranteed: 0, memory: 20, limitedBy: 'speed' },
  };
  const row = (over: object = {}) => ({ ...base, ...over }) as unknown as Figures;
  const load = { ...loadOf(request()), peak: 35 };
  const pick = (rows: Figures[], asked?: string) => recommend({ model: { repo: '', format: '', family: '', hasVision: false, compatChecked: true }, rows }, cards, load, asked);

  it('nothing when no row works', () => {
    const no = [{ replicas: 2 }, { verdict: 'does-not-fit' }, { requests: undefined }, { requests: { ...base.requests, likely: 0 } }, { compat: { status: 'does-not-start', notes: [] } }];
    expect(pick(no.map((o) => row(o)))).toEqual({ options: [], cardMissing: false });
  });

  it('sizes copies, servers and the memory of a talk; no range when the estimate guarantees nothing', () => {
    const { best } = pick([row()]);
    expect(best).toMatchObject({ copies: 4, gpus: 4, servers: 1, priceUsd: 4 * h200.priceUsd, limitedBy: 'speed', memory: { weights: 50, working: 10, talks: 30, kept: 10, perTalk: 1.5 } });
    expect(best).not.toHaveProperty('worst');
    // Nine copies of one card: two servers of eight.
    expect(pick([row({ requests: { ...base.requests, likely: 4, memory: 0, limitedBy: 'none' } })]).best).toMatchObject({ copies: 9, servers: 2, limitedBy: 'memory', memory: { perTalk: 30 } });
  });

  it('prefers the smaller group at the same price, then the one that holds more', () => {
    const two = row({ count: 2, requests: { ...base.requests, likely: 20 } });
    expect(pick([two, row()]).best!.perCopy).toBe(1);
    expect(pick([row({ requests: { ...base.requests, likely: 9 } }), row()]).best!.atOnce).toBe(10);
  });

  it('puts a card that does the job either way before a cheaper one that may need more', () => {
    const at = (likely: number, guaranteed: number) => ({ ...base.requests, likely, guaranteed });
    const { options } = pick([row({ requests: at(35, 12) }), row({ gpuId: b200.gpu.id, requests: at(35, 35) })]);
    expect(options.map((o) => [o.card, o.gpus, o.worst!.gpus])).toEqual([
      ['B200', 1, 1],
      ['H200', 1, 3],
    ]);
  });

  it('puts a card with partial support behind one a little dearer', () => {
    const rows = (notes: string[]) => [row({ requests: { ...base.requests, likely: 35 }, compat: { status: 'ok', notes } }), row({ gpuId: b200.gpu.id, requests: { ...base.requests, likely: 35 } })];
    expect(h200.priceUsd).toBeLessThan(b200.priceUsd);
    expect(h200.priceUsd * 1.3).toBeGreaterThan(b200.priceUsd);
    expect(pick(rows([])).best!.card).toBe('H200');
    const doubted = pick(rows(['partly supported: slower kernels']));
    expect(doubted.options[1]).toMatchObject({ card: 'H200', partial: true });
    // The user's own card stays the answer.
    expect(pick(rows(['partly supported: x']), h200.gpu.id).best!.card).toBe('H200');
  });

  it('is a planner row', () => expect(figuresSchema).toBeDefined());
});
