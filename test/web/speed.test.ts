import { afterEach, describe, expect, it } from 'vitest';
import { HubClient } from '../../src/hub/client';
import { calibrationFor, speedBasis, useLearnedSpeed, VLLM_CALIBRATION } from '../../src/planner/calibration';
import { BENCHMARKS_URL, CROSS_CHECK, CROSS_URL, crossPoints, crossPointsOf, learn, livePoints, liveRuns, minimize, pointsOf, quantile, readModel, type Run, type SpeedPoint } from '../../src/web/speed';
import { fakeHub, gpu, HUB, qwen, qwenRepo } from '../cli/fixtures';

afterEach(() => useLearnedSpeed(undefined));

const CARDS = [
  { ...gpu('h200-sxm-141gb'), name: 'H200' },
  { ...gpu('h100-sxm5-80gb'), name: 'H100' },
];
const Q = 'Qwen/Qwen3-8B';
const run = (over: Partial<Run> = {}): Run => ({ modelId: 'one', modelName: 'One', repo: Q, precision: 'BF16', gpu: { name: 'H200' }, gpuCount: 1, engine: 'vLLM', inputTokens: 220, outputTokens: 257, points: [{ concurrency: 4, outputTokS: 400, ttftP50Ms: 10 }], ...over });
const page = (data: object) => new Response(`<html><script id="__NEXT_DATA__" type="application/json">${JSON.stringify({ props: { pageProps: data } })}</script></html>`);

describe('liveRuns', () => {
  const site = (pages: Record<string, () => Response>, seen: string[] = []) =>
    ((url: string) => {
      seen.push(url);
      const p = pages[url.slice(BENCHMARKS_URL.length)];
      return p ? Promise.resolve(p()) : Promise.reject(new Error('no route'));
    }) as unknown as typeof fetch;

  it('reads the runs of every card the index lists, leaving out what is not a run', async () => {
    const seen: string[] = [];
    const get = site({ '': () => page({ gpus: [{ slug: 'h200' }, { gpu: { slug: 'l40s' } }, { slug: 'gone' }, { slug: 'busy' }] }), 'gpus/h200/': () => page({ runs: [run(), { repo: 'half' }] }), 'gpus/l40s/': () => page({}), 'gpus/busy/': () => new Response('', { status: 503 }) }, seen);
    expect(await liveRuns(get)).toEqual([run()]);
    expect(seen).toEqual(['', 'gpus/h200/', 'gpus/l40s/', 'gpus/gone/', 'gpus/busy/'].map((p) => BENCHMARKS_URL + p));
  });

  it('nothing from a page of another form, or addresses that are not names', async () => {
    expect(await liveRuns(site({ '': () => new Response('<html></html>') }))).toEqual([]);
    expect(await liveRuns(site({ '': () => new Response('<script id="__NEXT_DATA__">{}</script>') }))).toEqual([]);
    expect(await liveRuns(site({ '': () => page({ gpus: [{ slug: '../../x' }] }) }))).toEqual([]);
  });
});

describe('pointsOf', () => {
  it('turns tokens a second of all requests into those of one, without its wait', () => {
    // 4 requests × 257 tokens at 400 a second: 2.57 s, 10 ms of them before the first word.
    const [p, ...rest] = pointsOf(run(), qwen, CARDS);
    expect(rest).toEqual([]);
    expect(p).toMatchObject({ benchmark: 'one', tp: 1, concurrency: 4, inputLen: 220, outputLen: 257 });
    expect(p!.tokS).toBeCloseTo(256 / 2.56, 6);
    expect(pointsOf(run({ gpu: { name: 'H100 SXM' } }), qwen, CARDS)[0]!.gpu.name).toBe('H100');
  });

  it('leaves out other engines, cards and formats, and requests that queue', () => {
    for (const over of [{ engine: 'SGLang' }, { gpu: { name: 'MI300X' } }, { precision: 'FP8' }]) expect(pointsOf(run(over), qwen, CARDS), JSON.stringify(over)).toEqual([]);
    expect(pointsOf(run({ points: [{ concurrency: 4, outputTokS: 400, ttftP50Ms: 300 }] }), qwen, CARDS)).toEqual([]);
  });

  it('uses mixture-of-experts runs only with few requests: the same prompt wakes the same experts', () => {
    const moe = { ...qwen, profile: { ...qwen.profile, experts: 64, expertsPerToken: 4 } };
    const points = [1, 4, 8].map((concurrency) => ({ concurrency, outputTokS: 100 * concurrency, ttftP50Ms: 10 }));
    expect(pointsOf(run({ points }), moe, CARDS).map((p) => p.concurrency)).toEqual([1, 4]);
    expect(pointsOf(run({ points }), qwen, CARDS)).toHaveLength(3);
  });
});

const C = { name: 'cross', repo: Q, kv: 'auto' } as const;
const crossRun = (over: object = {}) => ({ framework: 'vllm', hardware: 'h200', precision: 'bf16', parallelism: 'TP1', spec_method: 'none', disagg: false, is_multinode: false, offload_mode: 'off', benchmark_type: 'single_turn', isl: 1000, osl: 1000, conc: 8, metrics: { median_tpot: 0.01 }, ...over });

describe('crossPointsOf', () => {
  it('keeps plain vLLM runs on a known card', () => {
    expect(crossPointsOf([crossRun()], C, qwen, CARDS)).toMatchObject([{ benchmark: 'cross', tp: 1, prompts: 'auto', concurrency: 8, inputLen: 900, outputLen: 900, tokS: 100 }]);
    const other = [{ hardware: 'mi300x' }, { hardware: undefined }, { parallelism: 'PP2' }, { metrics: undefined }, { metrics: { median_tpot: 0 } }, { isl: 0 }, { framework: 'sglang' }, { precision: 'fp8' }, { spec_method: 'mtp' }, { disagg: true }, { is_multinode: true }, { offload_mode: 'on' }, { benchmark_type: 'agentic' }];
    for (const over of other) expect(crossPointsOf([crossRun(over)], C, qwen, CARDS), JSON.stringify(over)).toEqual([]);
  });

  it('takes at most 60, spread over cards and loads', () => {
    const rows = [1, 2, 4, 8, 16].flatMap((conc) => ['h200', 'h100'].flatMap((hardware) => ['TP1', 'TP2'].flatMap((parallelism) => [500, 1000].flatMap((isl) => [500, 1000].map((osl) => crossRun({ conc, hardware, parallelism, isl, osl }))))));
    const points = crossPointsOf(rows, C, qwen, CARDS);
    expect(rows).toHaveLength(80);
    expect(points).toHaveLength(60);
    expect(new Set(points.map((p) => `${p.gpu.name} ${p.tp} ${p.inputLen} ${p.outputLen}`)).size).toBe(16);
  });
});

describe('quantile and minimize', () => {
  it('does the arithmetic', () => {
    expect([quantile([3, 1, 2], 0.5), quantile([1, 2], 1), quantile([], 0.5)]).toEqual([2, 2, 0]);
    // A curved valley: every kind of move is needed.
    const [x, y] = minimize(([a, b]) => (1 - a!) ** 2 + 100 * (b! - a! ** 2) ** 2, [-1.2, 1], 300) as [number, number];
    expect(x).toBeCloseTo(1, 3);
    expect(y).toBeCloseTo(1, 3);
    // Nowhere better: the simplex shrinks onto the start.
    expect(minimize(([a]) => (a === 0 ? 0 : 1), [0], 5)).toEqual([0]);
  });
});

/** Runs of a machine whose memory works at `share` of its rated speed. */
const measured = (benchmark: string, share: number): SpeedPoint[] =>
  CARDS.flatMap((card) =>
    [1, 4, 16].flatMap((concurrency) => {
      const tokS = (card.bandwidthGBs * share) / 16.4 / (1 + concurrency / 60);
      return pointsOf(run({ modelId: benchmark, gpu: { name: card.name }, points: [{ concurrency, outputTokS: tokS * concurrency, ttftP50Ms: 0 }] }), qwen, CARDS);
    }),
  );
const others = (share: number): SpeedPoint[] => measured('cross', share).map((p) => ({ ...p, prompts: 'auto' }));

describe('learn', () => {
  it('uses new values when they do better on what they had not seen, on both sites', () => {
    const { check, speed } = learn([...measured('a', 0.5), ...measured('b', 0.52)], others(0.5), 150);
    expect(check).toMatchObject({ accepted: true, points: 12, models: [{ name: 'a', points: 6 }, { name: 'b', points: 6 }], cross: { points: 6, models: [{ name: 'cross', points: 6 }] } });
    expect(check.after).toBeLessThan(check.before);
    expect(check.cross!.after).toBeLessThan(check.cross!.before);
    expect(1 - 1 / (1 + (speed!.calibration.spread as { decode: number }).decode)).toBeCloseTo(check.slower, 6);
    expect(speed).toMatchObject({ families: ['dense'], points: 12, maxInput: 220, base: 'fitted on 12 live vLLM benchmarks (a, b on H100, H200)' });
  });

  it('says so when there is no second site, and keeps the shipped values when it disagrees', () => {
    const points = [...measured('a', 0.5), ...measured('b', 0.52)];
    const alone = learn(points, [], 150);
    expect(alone.check.accepted).toBe(true);
    expect(alone.check).not.toHaveProperty('cross');
    const against = learn(points, others(0.9), 150);
    expect(against.check.cross!.after).toBeGreaterThan(against.check.cross!.before);
    expect(against).toEqual({ check: expect.objectContaining({ accepted: false }) });
  });

  it('keeps the shipped ones without a second model to check on, or without runs', () => {
    expect(learn(measured('a', 0.6))).toEqual({ check: { accepted: false, points: 6, models: [], before: 0, after: 0, slower: 0 } });
    expect(learn([]).check.accepted).toBe(false);
  });
});

describe('the learned values in the planner', () => {
  it('replace the generic vLLM ones only while in use', () => {
    const learned = { calibration: { ...VLLM_CALIBRATION, spread: { decode: 0.4, prefill: 0.5 } }, families: ['moe'], points: 99, maxInput: 1234, base: 'live' };
    useLearnedSpeed(learned);
    const h200 = gpu('h200-sxm-141gb');
    expect(calibrationFor('vllm', h200, 'fp8')).toBe(learned.calibration);
    expect(speedBasis('vllm', h200, 'mxfp4', 'moe', 1000)).toMatchObject({ kind: 'fitted', base: 'live', points: 99, validUpTo: 1234 });
    expect(speedBasis('vllm', h200, 'fp8', 'moe', 1000)).toMatchObject({ kind: 'fitted', decodePct: 40 });
    // A family no run had: the range is twice as wide.
    expect(speedBasis('vllm', h200, 'fp8', 'mla', 1000)).toMatchObject({ kind: 'estimated', decodePct: 80 });
    expect(speedBasis('sglang', h200, 'fp8', 'mla', 1000).base).not.toBe('live');
    useLearnedSpeed(undefined);
    expect(calibrationFor('vllm', h200, 'fp8')).toBe(VLLM_CALIBRATION);
  });
});

describe('live measurements', () => {
  const hub = new HubClient({ fetch: fakeHub({ [Q]: qwenRepo(), [CROSS_CHECK[0]!.repo]: qwenRepo(), 'a/gguf': { files: [{ path: 'm.gguf', size: 1 }], configs: {} } }), baseUrl: HUB, getToken: () => undefined });
  const down = (() => Promise.reject(new Error('no route'))) as typeof fetch;

  it('reads a model as the planner does', async () => {
    expect((await readModel(hub, Q)).parallel.weights).toBe('bf16');
    await expect(readModel(hub, 'a/gguf')).rejects.toThrow('has no safetensors weights');
  });

  it('gives the points of the runs whose model the hub has', async () => {
    const get = ((url: string) => Promise.resolve(url === BENCHMARKS_URL ? page({ gpus: [{ slug: 'h200' }] }) : page({ runs: [run(), run({ repo: 'a/gguf' })] }))) as unknown as typeof fetch;
    expect(await livePoints(get, hub, CARDS)).toMatchObject([{ benchmark: 'one', concurrency: 4 }]);
    expect(await livePoints(down, hub, CARDS)).toEqual([]);
  });

  it('leaves out a second-site benchmark that cannot be read', async () => {
    const seen: string[] = [];
    const get = ((url: string) => {
      seen.push(url);
      if (url.includes('Llama')) return Promise.resolve(new Response(JSON.stringify([crossRun()])));
      if (url.includes('gpt-oss')) return Promise.resolve(new Response('<html>are you a robot?</html>', { status: 403 }));
      return Promise.resolve(new Response('{"error":"x"}'));
    }) as unknown as typeof fetch;
    expect(await crossPoints(get, hub, CARDS)).toMatchObject([{ benchmark: CROSS_CHECK[0]!.name, tokS: 100, prompts: 'fp8' }]);
    expect(seen[0]).toBe(`${CROSS_URL}?model=Llama-3.3-70B-Instruct-FP8`);
    expect(await crossPoints(down, hub, CARDS)).toEqual([]);
  });
});
