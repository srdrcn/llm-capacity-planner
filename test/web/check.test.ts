import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import type { Gpu } from '../../src/planner/hardware';
import { bySite, computed, FASTGPU, INFERENCEX, measuredCases, missesOf, off, SITES, SPHERON, type Miss, type Run, type SiteMiss } from '../../src/web/check';
import { hubOf, readModel } from '../../src/web/model';
import { qwenRepo } from '../cli/fixtures';
import { cardNamed, CARDS, KERNELS, sourceOf } from '../helpers/live';

const gpus = CARDS.map((c) => c.gpu);
/** A web of a few pages; any other address is not found. */
const web = (pages: Record<string, unknown>): typeof fetch =>
  ((url: string) => {
    const page = pages[url];
    if (page instanceof Error) return Promise.reject(page);
    return Promise.resolve(page === undefined ? new Response('', { status: 404 }) : page instanceof Response ? page : new Response(typeof page === 'string' ? page : JSON.stringify(page)));
  }) as unknown as typeof fetch;
const next = (pageProps: unknown) => `<html><script id="__NEXT_DATA__" type="application/json">${JSON.stringify({ props: { pageProps } })}</script></html>`;

describe('Spheron', () => {
  const run = (over: Record<string, unknown> = {}) => ({
    repo: 'Qwen/Qwen3-8B',
    precision: 'BF16',
    gpu: { name: 'H100 SXM5' },
    gpuCount: 1,
    engine: 'vLLM',
    inputTokens: 1024,
    outputTokens: 101,
    points: [{ concurrency: 10, outputTokS: 1000, ttftP50Ms: 10 }],
    ...over,
  });
  const site = (runs: unknown) => web({ [SPHERON.page]: next({ gpus: [{ gpu: { slug: 'h100-sxm' } }] }), [`${SPHERON.page}gpus/h100-sxm/`]: next({ runs }) });

  it('the time of a word, from the words a second all requests share and the wait for the first', async () => {
    // 10 requests of 101 tokens at 1000 a second take 1010 ms; less the first word's 10, a hundred words in 1000 ms.
    expect(await SPHERON.runs(site([run()]), gpus)).toEqual([{ repo: 'Qwen/Qwen3-8B', gpu: cardNamed('H100').gpu, cards: 1, clients: 10, prompt: 1024, answer: 101, least: 1, kv: 'bfloat16', msPerToken: 10 }]);
  });

  it('leaves out runs that were queueing, on another engine or on a card that is not listed', async () => {
    const queued = { concurrency: 10, outputTokS: 1000, ttftP50Ms: 200 };
    expect(await SPHERON.runs(site([run({ points: [queued] }), run({ engine: 'SGLang' }), run({ gpu: { name: 'MI300X' } }), { odd: true }, null]), gpus)).toEqual([]);
    expect(await SPHERON.runs(site('nothing'), gpus)).toEqual([]);
  });

  it('leaves out a card whose page cannot be read, and gives nothing without the index', async () => {
    const index = next({ gpus: [{ slug: 'gone' }, { slug: 'cut' }, { slug: 'l40s' }] });
    const pages = { [SPHERON.page]: index, [`${SPHERON.page}gpus/cut/`]: new Error('no route'), [`${SPHERON.page}gpus/l40s/`]: next({ runs: [run({ gpu: { name: 'L40S' } })] }) };
    expect((await SPHERON.runs(web(pages), gpus)).map((r) => r.gpu.name)).toEqual(['L40S']);
    for (const page of ['<html>', next({}), '<script id="__NEXT_DATA__">{}</script>', next({ gpus: [{ slug: '../../etc' }] })]) expect(await SPHERON.runs(web({ [SPHERON.page]: page }), gpus)).toEqual([]);
    expect(await SPHERON.runs(web({}), gpus)).toEqual([]);
  });
});

describe('FastGPU', () => {
  const url = 'https://huggingface.co/datasets/fastgpu/llm-serving-gpu-benchmarks/resolve/main/llm-serving-gpu-benchmarks.csv';
  it('reads the time between words of its table', async () => {
    const csv = ['gpu,model_repo,users_at_once,ms_between_tokens', 'A100 80GB,Qwen/Qwen3-8B,16,14.2', 'H100 SXM,Qwen/Qwen3-8B,1,7', 'MI300X,Qwen/Qwen3-8B,1,7', 'H100 SXM,,1,7', 'H100 SXM,a/b,1,', ',a/b,1,7'].join('\n');
    expect((await FASTGPU.runs(web({ [url]: csv }), gpus)).map((r) => [r.gpu.name, r.clients, r.prompt, r.answer, r.msPerToken])).toEqual([
      ['A100', 16, 1024, 512, 14.2],
      ['H100', 1, 1024, 512, 7],
    ]);
    expect(await FASTGPU.runs(web({ [url]: 'something,else\n1,2' }), gpus)).toEqual([]);
    expect(await FASTGPU.runs(web({}), gpus)).toEqual([]);
  });
});

describe('InferenceX', () => {
  const url = (model: string) => `https://inferencex.semianalysis.com/api/v1/benchmarks?model=${model}`;
  const row = (over: Record<string, unknown> = {}) => ({ framework: 'vllm', hardware: 'h200', precision: 'fp4', parallelism: 'TP8', spec_method: 'none', disagg: false, is_multinode: false, offload_mode: 'off', benchmark_type: 'single_turn', isl: 1024, osl: 1024, conc: 64, metrics: { median_tpot: 0.012 }, ...over });

  it('plain vLLM runs of the models asked for, with the conversation memory of its recipe', async () => {
    const rows = [row(), row({ hardware: 'b200', parallelism: 'TP1' }), row({ framework: 'trt' }), row({ spec_method: 'mtp' }), row({ precision: 'fp8' }), row({ hardware: 'mi355x' }), row({ disagg: true })];
    const runs = await INFERENCEX.runs(web({ [url('gpt-oss-120b')]: rows }), gpus);
    expect(runs.map((r) => [r.repo, r.gpu.name, r.cards, r.kv, r.msPerToken, r.least])).toEqual([
      ['openai/gpt-oss-120b', 'H200', 8, 'bfloat16', 12, 0.8],
      ['openai/gpt-oss-120b', 'B200', 1, 'fp8', 12, 0.8],
    ]);
  });

  it('gives nothing when the site shows a page to people instead', async () => {
    expect(await INFERENCEX.runs(web({ [url('gpt-oss-120b')]: '<html>', [url('MiniMax-M3')]: { error: 'no' } }), gpus)).toEqual([]);
  });
});

describe('computed', () => {
  const source = sourceOf({ 'Qwen/Qwen3-8B': qwenRepo() });
  const model = readModel(hubOf(source, source.fetch), 'Qwen/Qwen3-8B');
  const run = (over: Partial<Run> = {}): Run => ({ repo: 'Qwen/Qwen3-8B', gpu: cardNamed('H100').gpu, cards: 1, clients: 16, prompt: 1024, answer: 256, least: 1, kv: 'bfloat16', msPerToken: 10, ...over });

  it('the time of a word as the page’s answer has it; more people wait longer, two cards are faster than one', async () => {
    const m = await model;
    const ms = (over?: Partial<Run>) => computed(run(over), m, KERNELS.cards) as number;
    // Qwen3-8B in BF16 on an H100, 16 at once: about 11 ms on published servers.
    expect(ms()).toBeGreaterThan(7);
    expect(ms()).toBeLessThan(14);
    expect(ms({ clients: 64 })).toBeGreaterThan(ms());
    expect(ms({ cards: 2 })).toBeLessThan(ms());
    expect(ms({ kv: 'fp8' })).toBeGreaterThan(0);
  });

  it('nothing for a card too small or of a generation nobody measured', async () => {
    const m = await model;
    const tiny: Gpu = { ...cardNamed('L4').gpu, cudaMiB: { min: 12_000, max: 12_000 } };
    expect(computed(run({ gpu: tiny }), m, KERNELS.cards)).toBeUndefined();
    expect(computed(run({ gpu: { ...tiny, name: 'R200', cc: 13 } }), m, KERNELS.cards)).toBeUndefined();
  });

  it('the misses of the runs that can be worked out, as measured over computed', async () => {
    const m = await model;
    const ms = computed(run(), m, KERNELS.cards) as number;
    const cases = [run({ msPerToken: ms * 1.25 }), run({ gpu: { ...cardNamed('L4').gpu, cudaMiB: { min: 12_000, max: 12_000 } } })].map((r) => ({ site: FASTGPU, run: r, model: m }));
    const [miss, ...rest] = missesOf(cases, KERNELS.cards) as [Miss, ...Miss[]];
    expect(rest).toEqual([]);
    expect(miss.ratio).toBeCloseTo(1.25, 10);
    // The computed time was a fifth below the measured one.
    expect(off(miss)).toBeCloseTo(0.2, 10);
  });
});

describe('bySite', () => {
  it('how near half and eight in ten of the runs were, site by site', () => {
    const run = (repo: string, card: string) => ({ repo, gpu: cardNamed(card).gpu }) as Run;
    const ratios = [1, 1.25, 0.8, 2, 1];
    const misses = ratios.map((ratio, i): Miss => ({ site: SPHERON, run: run(i < 2 ? 'a/b' : 'c/d', i < 4 ? 'H100' : 'L40S'), ratio }));
    expect(bySite([...misses, { site: FASTGPU, run: run('a/b', 'L4'), ratio: 0.5 }], '2026-12-28')).toEqual([
      { site: 'Spheron', page: SPHERON.page, on: '2026-12-28', runs: 5, models: 2, cards: 2, typical: 0.2, wide: 0.5, ratio: 1 },
      { site: 'FastGPU', page: FASTGPU.page, on: '2026-12-28', runs: 1, models: 1, cards: 1, typical: 1, wide: 1, ratio: 0.5 },
    ]);
    expect(bySite([], '2026-12-28')).toEqual([]);
  });

  it('the record the service starts with: every site, near enough for the third of room the answer keeps', () => {
    const kept = JSON.parse(readFileSync('data/accuracy.json', 'utf8')) as SiteMiss[];
    expect(kept.map((s) => s.site)).toEqual(SITES.map((s) => s.name));
    for (const s of kept) {
      expect(s.typical, s.site).toBeLessThan(0.15);
      expect(s.wide, s.site).toBeLessThan(0.3);
      expect(s.runs, s.site).toBeGreaterThan(50);
    }
  });
});

describe('measuredCases', () => {
  const csv = 'https://huggingface.co/datasets/fastgpu/llm-serving-gpu-benchmarks/resolve/main/llm-serving-gpu-benchmarks.csv';
  const table = ['gpu,model_repo,users_at_once,ms_between_tokens', ...['Qwen/Qwen3-8B', 'Qwen/Qwen3-8B', 'lab/None', 'lab/Cut', 'lab/Broken'].map((repo, i) => `H100 SXM,${repo},${i + 1},7`)].join('\n');

  it('a model at a time, with its runs; a model that cannot be read has none', async () => {
    const source = sourceOf({ 'Qwen/Qwen3-8B': qwenRepo(), 'lab/Broken': { files: [], configs: {} } });
    const hub = hubOf(source, source.fetch);
    const seen: string[][] = [];
    const cases = measuredCases({
      // One site answers, one refuses the connection, one has nothing.
      get: web({ [csv]: table, [SPHERON.page]: new Error('no route') }),
      gpus,
      hubFor: (repo) => (repo === 'lab/None' ? Promise.resolve(undefined) : repo === 'lab/Cut' ? Promise.reject(new Error('no route')) : Promise.resolve({ hub, repo })),
    });
    for await (const step of cases) seen.push(step.map((c) => `${c.site.name} ${c.run.repo} ${c.run.clients}`));
    expect(seen).toEqual([['FastGPU Qwen/Qwen3-8B 1', 'FastGPU Qwen/Qwen3-8B 2'], [], [], []]);
  });
});
