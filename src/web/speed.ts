/**
 * The speed model's efficiencies, learned from live measurements and checked on others:
 *
 *  - learned from Spheron, which publishes vLLM runs of open models on the cards it rents, each with the exact
 *    checkpoint, card, load and speed. No model or card is named here: what the site measures is used;
 *  - checked on SemiAnalysis InferenceX, runs of other models by other people, never learned from. Its answers name
 *    models its own way, so the few checkpoints it is asked for are written below (CROSS_CHECK), for this check only.
 *
 * The fit is the planner's own speed model (planner/perf.ts) with 12 efficiencies free. A fit is only as good as its
 * guess on what it has not seen, so that is what decides: each model is predicted by a fit on the others, and the new
 * values are used only when those errors, and the ones on the second site, are smaller than the current values'. The
 * declared error is the one of those unseen predictions, never the fit's own. When the second site cannot be read, the
 * answer says so and the first check stands alone.
 */
import { z } from 'zod';
import { readRemoteModel } from '../cli/model';
import type { HubClient } from '../hub/client';
import { repoLayout } from '../hub/formats';
import { kvElementBytes } from '../model/kv';
import { schedulerDefaults } from '../model/serving-fit';
import { speedFamily, VLLM_CALIBRATION, type Calibration, type LearnedSpeed } from '../planner/calibration';
import { loadPoint } from '../planner/capacity';
import type { Gpu } from '../planner/hardware';
import { plannerModel } from '../planner/model';
import { kvReadBytes } from '../planner/model-profile';
import { decodeStepMs, prefillMs } from '../planner/perf';

type PlannerModel = ReturnType<typeof plannerModel>;

/** The index of the measurements; a page for each card lists its runs. */
export const BENCHMARKS_URL = 'https://www.spheron.network/tools/llm-benchmarks/';

/** One measured run: how fast each of `concurrency` requests was generated. */
export interface SpeedPoint {
  /** The model without its number format: its versions are held out together. */
  benchmark: string;
  model: PlannerModel;
  gpu: Gpu;
  tp: number;
  concurrency: number;
  inputLen: number;
  outputLen: number;
  /** Tokens per second of one request once it writes. */
  tokS: number;
  /** Requests have prompts of their own, read between the others' tokens, and this KV cache format (undefined: one cached prompt for all). */
  prompts?: 'fp8' | 'auto';
}

const runSchema = z.object({
  modelId: z.string(),
  modelName: z.string(),
  /** The exact checkpoint, as model hubs name it. */
  repo: z.string(),
  precision: z.string(),
  gpu: z.object({ name: z.string() }),
  gpuCount: z.number().int().positive(),
  engine: z.string(),
  inputTokens: z.number().positive(),
  outputTokens: z.number().min(2),
  points: z.array(z.object({ concurrency: z.number().positive(), outputTokS: z.number().positive(), ttftP50Ms: z.number().nonnegative() })),
});
export type Run = z.output<typeof runSchema>;

/** The data a page carries for its own scripts, read as JSON (nothing of the page is executed). */
function pageData(html: string): Record<string, unknown> {
  const raw = /<script id="__NEXT_DATA__"[^>]*>(.*?)<\/script>/s.exec(html)?.[1];
  const data = raw === undefined ? undefined : (JSON.parse(raw) as { props?: { pageProps?: Record<string, unknown> } });
  return data?.props?.pageProps ?? {};
}

/** Every run published, from the index and the page of each card; a page that cannot be read is left out. */
export async function liveRuns(get: typeof fetch): Promise<Run[]> {
  const read = async (url: string) => {
    const res = await get(url);
    return res.ok ? pageData(await res.text()) : {};
  };
  const listed = z.array(z.object({ gpu: z.object({ slug: z.string().regex(/^[\w-]+$/) }) }).or(z.object({ slug: z.string().regex(/^[\w-]+$/) })));
  const gpus = listed.safeParse((await read(BENCHMARKS_URL)).gpus).data ?? [];
  const pages = await Promise.all(gpus.map((g) => read(`${BENCHMARKS_URL}gpus/${'gpu' in g ? g.gpu.slug : g.slug}/`).catch(() => ({}) as Record<string, unknown>)));
  return pages.flatMap((p) => (Array.isArray(p.runs) ? p.runs : [])).flatMap((r) => runSchema.safeParse(r).data ?? []);
}

/** Share of a request spent waiting for its first word above which it was queueing: more were sent than ran at once. */
const QUEUED = 0.1;

/**
 * Most requests at once of a mixture-of-experts run used. The site sends every request the same prompt, so its
 * batches use fewer different experts than real ones: with more requests than this the runs are too fast to learn from.
 */
const MOE_REQUESTS = 4;

/** A board's name without its form ("H100 SXM" is the H100 of the cards). */
const board = (name: string) => name.toLowerCase().replace(/ (sxm\d*|pcie|nvl)$/, '');

/** The points of a run this speed model describes: vLLM, tensor parallel, every request running. */
export function pointsOf(r: Run, model: PlannerModel, gpus: readonly Gpu[]): SpeedPoint[] {
  const gpu = gpus.find((g) => g.name.toLowerCase() === board(r.gpu.name));
  if (!gpu || r.engine !== 'vLLM' || r.precision.toLowerCase() !== model.parallel.weights) return [];
  return r.points.flatMap((p) => {
    // All the tokens written in a second are shared by the requests; what is left after the first word is writing.
    const totalS = (p.concurrency * r.outputTokens) / p.outputTokS;
    const firstS = p.ttftP50Ms / 1000;
    if (firstS > QUEUED * totalS || (model.profile.experts > 0 && p.concurrency > MOE_REQUESTS)) return [];
    return [{ benchmark: r.modelId, model, gpu, tp: r.gpuCount, concurrency: p.concurrency, inputLen: r.inputTokens, outputLen: r.outputTokens, tokS: (r.outputTokens - 1) / (totalS - firstS) }];
  });
}

export const CROSS_URL = 'https://inferencex.semianalysis.com/api/v1/benchmarks';

/** The second site's runs: its name of a benchmark, the checkpoint it runs and the KV cache format its recipe sets. */
export const CROSS_CHECK: readonly { name: string; repo: string; kv: 'fp8' | 'auto' }[] = [
  { name: 'Llama-3.3-70B-Instruct-FP8', repo: 'nvidia/Llama-3.3-70B-Instruct-FP8', kv: 'fp8' },
  { name: 'gpt-oss-120b', repo: 'openai/gpt-oss-120b', kv: 'auto' },
  { name: 'MiniMax-M3', repo: 'MiniMaxAI/MiniMax-M3-MXFP8', kv: 'auto' },
];

const crossSchema = z.object({
  framework: z.literal('vllm'),
  hardware: z.string(),
  precision: z.string(),
  parallelism: z.string().regex(/^TP\d+$/),
  spec_method: z.literal('none'),
  disagg: z.literal(false),
  is_multinode: z.literal(false),
  offload_mode: z.literal('off'),
  benchmark_type: z.literal('single_turn'),
  isl: z.number().positive(),
  osl: z.number().positive(),
  conc: z.number().positive(),
  metrics: z.object({ median_tpot: z.number().positive() }),
});

/** Most points of one benchmark used: more change nothing. */
const MAX_CROSS = 60;
/** InferenceX draws lengths between 80 and 100 % of the nominal ones. */
const MEAN_LENGTH = 0.9;

/** The second site's runs this speed model describes: plain vLLM, one server, tensor parallel only. */
export function crossPointsOf(rows: readonly unknown[], b: (typeof CROSS_CHECK)[number], model: PlannerModel, gpus: readonly Gpu[]): SpeedPoint[] {
  const precision = { bf16: 'bf16', fp8: 'fp8', nvfp4: 'fp4', mxfp4: 'fp4', int4: 'int4', int8: 'int8' }[model.parallel.weights];
  const out = rows.flatMap((row): SpeedPoint[] => {
    const r = crossSchema.safeParse(row).data;
    const gpu = gpus.find((g) => g.name.toLowerCase() === r?.hardware);
    if (!r || !gpu || r.precision !== precision) return [];
    return [{ benchmark: b.name, model, gpu, tp: Number(r.parallelism.slice(2)), concurrency: r.conc, inputLen: Math.round(r.isl * MEAN_LENGTH), outputLen: Math.round(r.osl * MEAN_LENGTH), tokS: 1 / r.metrics.median_tpot, prompts: b.kv }];
  });
  // Every n-th in a fixed order: cards, sizes and loads stay in proportion.
  out.sort((a, z) => a.gpu.id.localeCompare(z.gpu.id) || a.tp - z.tp || a.inputLen - z.inputLen || a.outputLen - z.outputLen || a.concurrency - z.concurrency);
  const step = Math.max(1, out.length / MAX_CROSS);
  return Array.from({ length: Math.min(out.length, MAX_CROSS) }, (_, i) => out[Math.floor(i * step)] as SpeedPoint);
}

const at = (x: number) => ({ min: x, max: x });

/** The free efficiencies: [lowest, highest] each may take, and where it lives in a calibration. */
const PARAMS: { range: [number, number]; get: (c: Calibration) => number }[] = [
  { range: [0.4, 1], get: (c) => c.decodeWeightEff.min },
  { range: [0.2, 1], get: (c) => c.kvReadEff.min },
  { range: [0.2, 1], get: (c) => c.decodeMfu.min },
  { range: [1, 200], get: (c) => c.layerOverheadUs.min },
  { range: [0.1, 300], get: (c) => c.moeLayerExtraUs.min },
  { range: [0.01, 10], get: (c) => c.moeExpertUs.min },
  { range: [0.001, 5], get: (c) => c.seqLayerUs.min },
  { range: [0.1, 1], get: (c) => c.formatMfuScale.fp8 },
  { range: [0.05, 1], get: (c) => c.formatMfuScale.fp4 },
  { range: [0.4, 1], get: (c) => c.formatBwScale.fp8 },
  { range: [0.2, 1], get: (c) => c.formatBwScale.fp4 },
  { range: [0.3, 1], get: (c) => c.linkEff.min },
];

/** Free variables (any real number) to efficiencies inside their ranges, and back. */
const decode = (u: readonly number[]) => PARAMS.map(({ range: [lo, hi] }, i) => lo + (hi - lo) / (1 + Math.exp(-(u[i] as number))));
const encode = (c: Calibration) =>
  PARAMS.map(({ range: [lo, hi], get }) => {
    const f = Math.min(0.999, Math.max(0.001, (get(c) - lo) / (hi - lo)));
    return Math.log(f / (1 - f));
  });

function calibrationOf(u: readonly number[], spread: number): Calibration {
  const [w, k, d, l, m, e, s, f8, f4, b8, b4, g] = decode(u) as [number, number, number, number, number, number, number, number, number, number, number, number];
  return {
    ...VLLM_CALIBRATION,
    decodeWeightEff: at(w),
    kvReadEff: at(k),
    decodeMfu: at(d),
    layerOverheadUs: at(l),
    moeLayerExtraUs: at(m),
    moeExpertUs: at(e),
    seqLayerUs: at(s),
    formatMfuScale: { fp8: f8, fp4: f4 },
    formatBwScale: { fp8: b8, fp4: b4 },
    linkEff: at(g),
    spread: { decode: spread, prefill: Math.max(spread, (VLLM_CALIBRATION.spread as { prefill: number }).prefill) },
  };
}

/** What the speed model says for a run: writing alone, or halfway to writing with the others' prompts read between steps. */
function predict(p: SpeedPoint, c: Calibration): number {
  const { profile, layout: kvLayout, sparseTopk, parallel } = p.model;
  const { weights } = parallel;
  const layout = { gpu: p.gpu, count: p.tp, tp: p.tp, pp: 1 };
  const cal = { ...c, spread: { decode: 0, prefill: 0 } };
  const kvBytesPerSeq = kvReadBytes(kvLayout, kvElementBytes('vllm', p.prompts ?? 'auto'), p.tp, p.inputLen + p.outputLen / 2, sparseTopk);
  const stepMs = (batch: number) => decodeStepMs({ profile, layout, batch, kvBytesPerSeq, weights, cal });
  const alone = 1000 / stepMs(p.concurrency).min;
  if (p.prompts === undefined) return alone;
  const { batchedTokens } = schedulerDefaults('vllm', p.gpu.cudaMiB.max, p.tp);
  const speed = { stepMs, prefillMs: (tokens: number) => prefillMs({ profile, layout, tokens, batchedTokens, weights, cal }), batchedTokens, requestOverheadMs: cal.requestOverheadMs };
  const load = { maxContext: p.inputLen + p.outputLen, typicalContext: p.inputLen, outputTokens: p.outputLen, minTokS: 0, maxTtftMs: 0, activeShare: 1, safety: 1, cachedShare: 0 };
  return (alone + loadPoint(speed, load, p.concurrency).tokS.min) / 2;
}

/** Relative errors of a calibration on some runs. */
const errors = (set: readonly SpeedPoint[], c: Calibration) => set.map((p) => Math.abs(p.tokS / predict(p, c) - 1));

/** The value a share `q` of the errors stays under. */
export function quantile(values: readonly number[], q: number): number {
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.min(sorted.length - 1, Math.floor(q * sorted.length))] ?? 0;
}

/** Nelder–Mead: the lowest point of `f` found from `start` in `steps` moves. */
export function minimize(f: (u: number[]) => number, start: readonly number[], steps: number): number[] {
  const n = start.length;
  const point = (u: number[]) => ({ u, y: f(u) });
  let simplex = [point([...start]), ...start.map((_, i) => point(start.map((v, j) => (i === j ? v + 0.7 : v))))];
  for (let k = 0; k < steps; k++) {
    simplex.sort((a, b) => a.y - b.y);
    const best = simplex[0] as { u: number[]; y: number };
    const worst = simplex[n] as { u: number[]; y: number };
    const centre = start.map((_, j) => simplex.slice(0, n).reduce((s, p) => s + (p.u[j] as number), 0) / n);
    const along = (t: number) => point(centre.map((v, j) => v + t * ((worst.u[j] as number) - v)));
    const reflected = along(-1);
    if (reflected.y < best.y) {
      const further = along(-2);
      simplex[n] = further.y < reflected.y ? further : reflected;
    } else if (reflected.y < (simplex[n - 1] as { y: number }).y) simplex[n] = reflected;
    else {
      const inside = along(0.5);
      if (inside.y < worst.y) simplex[n] = inside;
      else simplex = simplex.map((p) => (p === best ? p : point(p.u.map((v, j) => (v + (best.u[j] as number)) / 2))));
    }
  }
  return (simplex.sort((a, b) => a.y - b.y)[0] as { u: number[] }).u;
}

const byBenchmark = (points: readonly SpeedPoint[]) => [...new Set(points.map((p) => p.benchmark))].map((b) => points.filter((p) => p.benchmark === b));
const mean = (v: readonly number[]) => v.reduce((a, b) => a + b, 0) / v.length;

/** The efficiencies that fit some runs best: every model weighs the same, and values nothing measures stay where they are. */
function fit(points: readonly SpeedPoint[], steps: number): number[] {
  const start = encode(VLLM_CALIBRATION);
  const groups = byBenchmark(points);
  return minimize(
    (u) => {
      const c = calibrationOf(u, 0);
      const miss = mean(groups.map((g) => mean(g.map((p) => Math.min(1, Math.abs(Math.log(p.tokS / predict(p, c))))))));
      return miss + 0.002 * mean(u.map((v, i) => (v - (start[i] as number)) ** 2));
    },
    start,
    steps,
  );
}

/** Typical relative errors on some runs, model by model: the shipped values' and the new ones'. */
export interface Errors {
  points: number;
  models: { name: string; points: number; before: number; after: number }[];
  /** Means over the models. */
  before: number;
  after: number;
}

/** How a fit did on what it had not seen (module comment). */
export interface SpeedCheck extends Errors {
  accepted: boolean;
  /** The second site's runs; undefined when it could not be read. */
  cross?: Errors;
  /** Nine out of ten unseen runs are at most this share slower than predicted. */
  slower: number;
}

const NINE_OF_TEN = 0.9;

/** Predictions of runs the values were not fitted on, model by model. */
function judge(groups: readonly SpeedPoint[][], calibrationFor: (g: readonly SpeedPoint[]) => Calibration): Errors & { slower: number } {
  const models = groups.map((g) => {
    const c = calibrationFor(g);
    return { name: (g[0] as SpeedPoint).benchmark, points: g.length, before: quantile(errors(g, VLLM_CALIBRATION), 0.5), after: quantile(errors(g, c), 0.5), slower: quantile(g.map((p) => Math.max(0, 1 - p.tokS / predict(p, c))), NINE_OF_TEN) };
  });
  const over = (key: 'before' | 'after' | 'slower') => mean(models.map((m) => m[key]));
  return { points: groups.flat().length, models: models.map(({ slower: _, ...m }) => m), before: over('before'), after: over('after'), slower: over('slower') };
}

/** Fits on the runs and decides, with the second site's when there are any, whether the result may replace the shipped values. */
export function learn(points: readonly SpeedPoint[], cross: readonly SpeedPoint[] = [], steps = 350): { check: SpeedCheck; speed?: LearnedSpeed } {
  const groups = byBenchmark(points);
  // Nothing to check a fit on: the shipped values stay.
  if (groups.length < 2) return { check: { accepted: false, points: points.length, models: [], before: 0, after: 0, slower: 0 } };
  const { slower, ...own } = judge(groups, (g) => calibrationOf(fit(points.filter((p) => !g.includes(p)), steps), 0));
  const learned = fit(points, steps);
  const second = cross.length ? judge(byBenchmark(cross), () => calibrationOf(learned, 0)) : undefined;
  const worst = Math.min(0.8, Math.max(slower, second?.slower ?? 0));
  const check: SpeedCheck = {
    accepted: own.after < own.before && (!second || second.after < second.before),
    ...own,
    ...(second ? { cross: { points: second.points, models: second.models, before: second.before, after: second.after } } : {}),
    slower: worst,
  };
  if (!check.accepted) return { check };
  const cards = [...new Set(points.map((p) => p.gpu.name))].sort().join(', ');
  return {
    check,
    speed: {
      // A speed a share x lower is a step 1 / (1 - x) times longer.
      calibration: calibrationOf(learned, 1 / (1 - worst) - 1),
      families: [...new Set([...points, ...cross].map((p) => speedFamily(p.model.family)))],
      points: points.length,
      maxInput: Math.max(...[...points, ...cross].map((p) => p.inputLen)),
      base: `fitted on ${points.length} live vLLM benchmarks (${own.models.map((m) => m.name).join(', ')} on ${cards})`,
    },
  };
}

/** A model as the planner sees it, read from a hub. */
export async function readModel(hub: HubClient, repo: string): Promise<PlannerModel> {
  const info = await hub.info(repo);
  const variant = repoLayout(await hub.files(repo), { name: repo, tags: info.tags }).safetensors[0];
  if (!variant) throw new Error(`${repo} has no safetensors weights`);
  const remote = await readRemoteModel(hub, repo, 'main', variant);
  return plannerModel(remote.config, remote.facts, remote.shape, remote.tensors, repo);
}

/** The points of every run whose model a hub has; one that cannot be read is left out. */
export async function livePoints(get: typeof fetch, hub: HubClient, gpus: readonly Gpu[]): Promise<SpeedPoint[]> {
  const runs = await liveRuns(get).catch(() => []);
  const repos = [...new Set(runs.map((r) => r.repo))];
  const models = new Map(await Promise.all(repos.map(async (repo) => [repo, await readModel(hub, repo).catch(() => undefined)] as const)));
  return runs.flatMap((r) => {
    const model = models.get(r.repo);
    return model ? pointsOf(r, model, gpus) : [];
  });
}

/** The second site's points; a benchmark that cannot be read, or asks whether a person is reading, is left out. */
export async function crossPoints(get: typeof fetch, hub: HubClient, gpus: readonly Gpu[]): Promise<SpeedPoint[]> {
  const sets = await Promise.all(
    CROSS_CHECK.map(async (b) => {
      try {
        const res = await get(`${CROSS_URL}?model=${encodeURIComponent(b.name)}`);
        const rows = res.ok ? ((await res.json()) as unknown) : [];
        return Array.isArray(rows) && rows.length ? crossPointsOf(rows, b, await readModel(hub, b.repo), gpus) : [];
      } catch {
        return [];
      }
    }),
  );
  return sets.flat();
}
