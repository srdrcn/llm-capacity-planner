import { beforeAll, describe, expect, it } from 'vitest';
import accuracy from '../../data/accuracy.json';
import { listUrl, PIN_URL, readKernels, type Kernels } from '../../src/kernels/package';
import { computed, FASTGPU, SPHERON, type Run, type SiteMiss } from '../../src/web/check';
import { ENGINE_URL, kindsUrl, liveData, refreshed, type Live } from '../../src/web/live';
import { hubOf, readModel, type ReadModel } from '../../src/web/model';
import { RECIPES } from '../../src/web/recipe';
import type { ModelSource } from '../../src/web/sources';
import { qwenRepo } from '../cli/fixtures';
import { cardNamed, KERNELS, outside, sourceOf, type Page } from '../helpers/live';
import { aisim, B200, b200Files, revisionOf } from '../helpers/dataset';

const HOUR = 3600_000;
const DAY = 24 * HOUR;

describe('refreshed', () => {
  it('shares a reading, keeps it for its time, then reads again', async () => {
    let now = 0;
    let n = 0;
    const r = refreshed(() => Promise.resolve(++n), 100, () => now);
    expect(r.peek()).toBeUndefined();
    expect(await Promise.all([r.get(), r.get()])).toEqual([1, 1]);
    expect(r.peek()).toEqual({ value: 1, readAt: '1970-01-01T00:00:00.000Z' });
    now = 99;
    expect(await r.get()).toBe(1);
    now = 100;
    expect(r.peek()).toBeUndefined();
    expect(await r.get()).toBe(2);
  });

  it('gives the failure, not the old value, and asks again next time', async () => {
    let now = 0;
    let fail = false;
    const r = refreshed(() => (fail ? Promise.reject(new Error('down')) : Promise.resolve('ok')), 100, () => now);
    await r.get();
    now = 200;
    fail = true;
    await expect(r.get()).rejects.toThrow('down');
    fail = false;
    expect(await r.get()).toBe('ok');
    // The clock of the machine when none is given.
    expect(await refreshed(() => Promise.resolve(1), 10).get()).toBe(1);
  });
});

describe('cards, suggestions and the engine', () => {
  const listed = sourceOf({}, { list: () => Promise.resolve([{ id: 'a/Chat-9B', license: 'mit', createdAt: '1969-12-31', popularity: 9999 }]) });

  it('are read from their sites', async () => {
    const live = liveData(outside(), [listed], (s) => s.fetch, () => 0);
    const cards = await live.cards.get();
    expect(cards.length).toBeGreaterThan(5);
    expect(cards.find((c) => c.gpu.name === 'H100')?.rent).toEqual({ low: 2.02, usual: 3.72, clouds: 51 });
    expect((await live.suggestions.get()).sizes.small[0]).toMatchObject({ id: 'a/Chat-9B' });
    // The kinds of model it runs, without those it no longer does.
    expect(await live.engine.get()).toEqual({ version: '9.9.9', kinds: new Set(['Qwen3ForCausalLM']) });
    // On the clock of the machine when none is given.
    expect(liveData(outside(), [listed], (s) => s.fetch).cards.peek()).toBeUndefined();
  });

  it('an engine whose release or list cannot be read is asked again within the hour', async () => {
    let now = 0;
    const engine = async (pages: Record<string, Page | undefined>) => {
      const live = liveData(outside(pages), [listed], (s) => s.fetch, () => now);
      now = 0;
      const first = await live.engine.get();
      now = HOUR - 1;
      expect(live.engine.peek()).toBeDefined();
      now = HOUR;
      expect(live.engine.peek()).toBeUndefined();
      return first;
    };
    expect(await engine({ [ENGINE_URL]: undefined })).toBeUndefined();
    expect(await engine({ [ENGINE_URL]: '{}' })).toBeUndefined();
    expect(await engine({ [ENGINE_URL]: new Error('no route') })).toBeUndefined();
    expect(await engine({ [kindsUrl('9.9.9')]: undefined })).toEqual({ version: '9.9.9' });
    expect(await engine({ [kindsUrl('9.9.9')]: new Error('no route') })).toEqual({ version: '9.9.9' });
    // With both read, a day.
    const live = liveData(outside(), [listed], (s) => s.fetch, () => now);
    await live.engine.get();
    now += DAY - 1;
    expect(live.engine.peek()).toBeDefined();
  });

  it('what the engine’s team says of a model: their lists are kept a day, and asked for again within the hour when they could not be read', async () => {
    let now = 0;
    let open = false;
    const seen: string[] = [];
    const page = (body: unknown) => () => (open ? new Response(JSON.stringify(body)) : new Response('', { status: 503 }));
    const live = liveData(outside({ [`${RECIPES}/models.json`]: page([{ hf_id: 'lab/A' }]), [`${RECIPES}/taxonomy.json`]: page({ hardware_profiles: { h100: { brand: 'NVIDIA', compute_arch: 'sm90' } } }), [`${RECIPES}/lab/A.json`]: page({ meta: { hardware: { h100: 'verified' } } }) }, seen), [listed], (s) => s.fetch, () => now);
    expect(await live.recipe(['lab/A'])).toBeUndefined();
    open = true;
    now = HOUR - 1;
    expect(await live.recipe(['lab/A'])).toBeUndefined();
    now = HOUR;
    expect(await live.recipe(['lab/A'])).toMatchObject({ id: 'lab/A', tried: ['h100'] });
    now += DAY - 1;
    expect(await live.recipe(['lab/B'])).toBeUndefined();
    expect(seen.filter((u) => u.endsWith('/models.json'))).toHaveLength(2);
  });
});

describe('upkeep', () => {
  const Q = 'Qwen/Qwen3-8B';
  const csv = 'https://huggingface.co/datasets/fastgpu/llm-serving-gpu-benchmarks/resolve/main/llm-serving-gpu-benchmarks.csv';
  const hub = sourceOf({ [Q]: qwenRepo() });
  /** A state of the dataset in which the H100 is measured as the B200 is. */
  const state = (revision: string) => aisim(b200Files('0.24.0', 'h100_sxm'), { h100_sxm: B200.replaceAll('b200', 'h100').replace('sm_version: 100', 'sm_version: 90') }, revision);
  const [known, next] = [KERNELS.revision, revisionOf('9')];
  let model: ReadModel;
  let faster: Kernels;
  beforeAll(async () => {
    model = await readModel(hubOf(hub, hub.fetch), Q);
    faster = await readKernels(outside(state(next)), [cardNamed('H100').gpu]);
  });

  /** FastGPU's table, with the times these measurements would give multiplied by `by`. */
  const measured = (kernels: Kernels, by = 1) => {
    const rows = [1, 4, 16, 64].map((clients) => {
      const run: Run = { repo: Q, gpu: cardNamed('H100').gpu, cards: 1, clients, prompt: 1024, answer: 512, least: 1, kv: 'bfloat16', msPerToken: 1 };
      return `H100 SXM,${Q},${clients},${((computed(run, model, kernels.cards) as number) * by).toFixed(4)}`;
    });
    return ['gpu,model_repo,users_at_once,ms_between_tokens', ...rows].join('\n');
  };
  let now: number;
  const start = (pages: Record<string, Page | undefined>, sources: ModelSource[] = [hub], seen: string[] = []) => {
    now = Date.parse('2027-01-05T10:00:00Z');
    return liveData(outside(pages, seen), sources, (s) => s.fetch, () => now);
  };
  /** Works until nothing is due; how many pieces it took. */
  const work = async (live: Live) => {
    let steps = 0;
    while (await live.upkeep()) steps++;
    return steps;
  };
  const fast = (live: Live) => live.accuracy().find((a) => a.site === 'FastGPU') as SiteMiss;

  it('starts with the measurements and the record it was built with, and does nothing by itself', () => {
    const seen: string[] = [];
    const live = start({}, [hub], seen);
    expect(live.kernels()).toBe(KERNELS);
    expect(live.accuracy()).toEqual(accuracy);
    expect(seen).toEqual([]);
  });

  it('compares itself with the published runs once a day, a small piece at a time', async () => {
    const live = start({ ...state(known), [csv]: measured(KERNELS, 1.25) });
    // Are there newer measurements; the runs of the one model; the record.
    expect(await work(live)).toBe(3);
    expect(live.kernels()).toBe(KERNELS);
    // A fifth below the measured times. The sites that did not answer keep their last result, with its date.
    expect(fast(live)).toEqual({ site: 'FastGPU', page: FASTGPU.page, on: '2027-01-05', runs: 4, models: 1, cards: 1, typical: 0.2, wide: 0.2, ratio: 1.25 });
    expect(live.accuracy().map((a) => [a.site, a.on])).toEqual([['FastGPU', '2027-01-05'], ...accuracy.filter((a) => a.site !== 'FastGPU').map((a) => [a.site, a.on])]);
    now += DAY - 1;
    expect(await work(live)).toBe(0);
    now += 1;
    expect(await work(live)).toBe(3);
    expect(fast(live).on).toBe('2027-01-06');
  });

  it('newer measurements are used when they do no worse on measured servers', async () => {
    const live = start({ ...state(next), [csv]: measured(faster) });
    await live.upkeep();
    // Not before they were tried.
    expect(live.kernels()).toBe(KERNELS);
    expect(await work(live)).toBe(2);
    expect(live.kernels()).toMatchObject({ engine: '0.24.0', revision: next, published: '2027-01-02' });
    // Its cards come first; one it no longer measures keeps what was known.
    expect(live.kernels().cards[0]).toEqual(faster.cards[0]);
    expect(live.kernels().cards.map((c) => c.system).sort()).toEqual(KERNELS.cards.map((c) => c.system).sort());
    expect(fast(live)).toMatchObject({ typical: 0, ratio: 1 });
    // Used from then on: nothing newer the next day.
    now += DAY;
    expect(await work(live)).toBe(3);
    expect(live.kernels().revision).toBe(next);
  });

  it('newer measurements that do worse there, or could not be tried, are left alone', async () => {
    const lists = (seen: string[]) => seen.filter((u) => u === listUrl(next)).length;
    const seen: string[] = [];
    const worse = start({ ...state(next), [csv]: measured(KERNELS) }, [hub], seen);
    await work(worse);
    expect(worse.kernels()).toBe(KERNELS);
    expect(fast(worse)).toMatchObject({ typical: 0, ratio: 1 });
    // What did worse is not read again the next day; what could not be tried is.
    now += DAY;
    await work(worse);
    expect(lists(seen)).toBe(1);
    const again: string[] = [];
    const untried = start(state(next), [hub], again);
    await work(untried);
    expect(untried.kernels()).toBe(KERNELS);
    expect(untried.accuracy()).toEqual(accuracy);
    now += DAY;
    await work(untried);
    expect(lists(again)).toBe(2);
  });

  it('a site that is down is asked again the next day; meanwhile the comparison is made', async () => {
    const live = start({ [PIN_URL]: new Error('no route'), [csv]: measured(KERNELS) });
    await expect(live.upkeep()).rejects.toThrow('no route');
    expect(await work(live)).toBe(2);
    expect(fast(live).on).toBe('2027-01-05');
  });

  it('reads the models from the first site that has them', async () => {
    const cut = sourceOf({}, { locate: () => Promise.reject(new Error('no route')) });
    const pages = { ...state(known), [csv]: measured(KERNELS), [SPHERON.page]: new Error('no route') };
    const live = start(pages, [cut, sourceOf({}), hub]);
    await work(live);
    expect(fast(live)).toMatchObject({ on: '2027-01-05', runs: 4 });
    const nowhere = start(pages, [cut, sourceOf({})]);
    await work(nowhere);
    expect(nowhere.accuracy()).toEqual(accuracy);
  });
});
