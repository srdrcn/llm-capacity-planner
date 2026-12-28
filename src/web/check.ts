/**
 * How far the calculation is from servers other people measured. Three sites publish vLLM runs with the checkpoint, the
 * card, the load and the speed; none of them is used to make the calculation. Each run is worked out exactly as the
 * page's answer is, and only the misses are kept. Nothing is adjusted by it: it says how much to trust the answer.
 *
 *  - Spheron and FastGPU name the exact checkpoint;
 *  - SemiAnalysis InferenceX names models its own way, so the few asked for are written below, for this check only.
 */
import { z } from 'zod';
import type { HubClient } from '../hub/client';
import { stepCost } from '../kernels/cost';
import { measuredFor } from '../kernels/package';
import type { CardKernels, KvFormat } from '../kernels/tables';
import { weightsPerGpu } from '../model/weights-exact';
import type { Gpu } from '../planner/hardware';
import { cardRoom } from '../planner/room';
import { randomFrom } from '../sizing/load';
import { simulate, type Request } from '../sizing/simulate';
import { parseCsv } from './csv';
import { readModel, type ReadModel } from './model';

/** A measured run: how long each of `clients` requests waited for a word while it was being written. */
export interface Run {
  repo: string;
  gpu: Gpu;
  cards: number;
  clients: number;
  /** Tokens of a request and of its answer; `least`: the shortest are this share of them, the others spread evenly. */
  prompt: number;
  answer: number;
  least: number;
  kv: KvFormat;
  msPerToken: number;
}

export interface Site {
  name: string;
  /** The page people can read. */
  page: string;
  runs(get: typeof fetch, gpus: readonly Gpu[]): Promise<Run[]>;
}

/** A board's name without its form or its size ("H100 SXM" is the H100 of the cards, "A100 80GB" the A100). */
const board = (name: string) => name.toLowerCase().replace(/ (sxm\d*|pcie|nvl|80 ?gb)$/, '');
const named = (gpus: readonly Gpu[], name: string) => gpus.find((g) => g.name.toLowerCase() === board(name));

const spheronRun = z.object({
  repo: z.string(),
  precision: z.string(),
  gpu: z.object({ name: z.string() }),
  gpuCount: z.number().int().positive(),
  engine: z.literal('vLLM'),
  inputTokens: z.number().positive(),
  outputTokens: z.number().min(2),
  points: z.array(z.object({ concurrency: z.number().positive(), outputTokS: z.number().positive(), ttftP50Ms: z.number().nonnegative() })),
});

/** The data a page carries for its own scripts, read as JSON (nothing of the page is executed). */
function pageData(html: string): Record<string, unknown> {
  const raw = /<script id="__NEXT_DATA__"[^>]*>(.*?)<\/script>/s.exec(html)?.[1];
  const data = raw === undefined ? undefined : (JSON.parse(raw) as { props?: { pageProps?: Record<string, unknown> } });
  return data?.props?.pageProps ?? {};
}

/** Share of a request spent waiting for its first word above which it was queueing: more were sent than ran at once. */
const QUEUED = 0.1;
const slug = z.string().regex(/^[\w-]+$/);

export const SPHERON: Site = {
  name: 'Spheron',
  page: 'https://www.spheron.network/tools/llm-benchmarks/',
  async runs(get, gpus) {
    const read = async (url: string) => {
      const res = await get(url);
      return res.ok ? pageData(await res.text()) : {};
    };
    // The index names the cards; the page of each lists its runs. A page that cannot be read is left out.
    const cards = z.array(z.object({ gpu: z.object({ slug }) }).or(z.object({ slug }))).safeParse((await read(this.page)).gpus).data ?? [];
    const pages = await Promise.all(cards.map((c) => read(`${this.page}gpus/${'gpu' in c ? c.gpu.slug : c.slug}/`).catch(() => ({}) as Record<string, unknown>)));
    return pages
      .flatMap((p) => (Array.isArray(p.runs) ? p.runs : []))
      .flatMap((row) => {
        const r = spheronRun.safeParse(row).data;
        const gpu = r && named(gpus, r.gpu.name);
        if (!r || !gpu) return [];
        return r.points.flatMap((p): Run[] => {
          // All the tokens written in a second are shared by the requests; what is left after the first word is writing.
          const total = (p.concurrency * r.outputTokens * 1000) / p.outputTokS;
          if (p.ttftP50Ms > QUEUED * total) return [];
          return [{ repo: r.repo, gpu, cards: r.gpuCount, clients: p.concurrency, prompt: r.inputTokens, answer: r.outputTokens, least: 1, kv: 'bfloat16', msPerToken: (total - p.ttftP50Ms) / (r.outputTokens - 1) }];
        });
      });
  },
};

export const FASTGPU: Site = {
  name: 'FastGPU',
  page: 'https://fastgpu.co/llm-tokens-per-second',
  async runs(get, gpus) {
    const res = await get('https://huggingface.co/datasets/fastgpu/llm-serving-gpu-benchmarks/resolve/main/llm-serving-gpu-benchmarks.csv');
    if (!res.ok) return [];
    return parseCsv(await res.text()).flatMap((r): Run[] => {
      const gpu = named(gpus, r.gpu ?? '');
      const [clients, msPerToken] = [Number(r.users_at_once), Number(r.ms_between_tokens)];
      return gpu && r.model_repo && clients > 0 && msPerToken > 0 ? [{ repo: r.model_repo, gpu, cards: 1, clients, prompt: 1024, answer: 512, least: 1, kv: 'bfloat16', msPerToken }] : [];
    });
  },
};

const CROSS_URL = 'https://inferencex.semianalysis.com/api/v1/benchmarks';
/** The benchmarks asked for: the site's name and format, the checkpoint it runs, and the card generations its recipe halves the conversation memory on. */
const CROSS: readonly { name: string; precision: string; repo: string; small: RegExp }[] = [
  { name: 'Llama-3.3-70B-Instruct-FP8', precision: 'fp8', repo: 'nvidia/Llama-3.3-70B-Instruct-FP8', small: /./ },
  { name: 'gpt-oss-120b', precision: 'fp4', repo: 'openai/gpt-oss-120b', small: /^b/ },
  { name: 'MiniMax-M3', precision: 'fp8', repo: 'MiniMaxAI/MiniMax-M3-MXFP8', small: /^b/ },
];

const crossRun = z.object({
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

export const INFERENCEX: Site = {
  name: 'SemiAnalysis InferenceX',
  page: 'https://inferencex.semianalysis.com/',
  async runs(get, gpus) {
    const sets = await Promise.all(
      CROSS.map(async (b): Promise<Run[]> => {
        // A benchmark that cannot be read, or asks whether a person is reading, is left out.
        const res = await get(`${CROSS_URL}?model=${encodeURIComponent(b.name)}`);
        const rows = res.ok ? ((await res.json().catch(() => [])) as unknown) : [];
        return (Array.isArray(rows) ? rows : []).flatMap((row) => {
          const r = crossRun.safeParse(row).data;
          const gpu = r && named(gpus, r.hardware);
          if (!r || !gpu || r.precision !== b.precision) return [];
          // Its lengths are drawn between 80 and 100 % of the nominal ones.
          return [{ repo: b.repo, gpu, cards: Number(r.parallelism.slice(2)), clients: r.conc, prompt: r.isl, answer: r.osl, least: 0.8, kv: b.small.test(r.hardware) ? 'fp8' : 'bfloat16', msPerToken: r.metrics.median_tpot * 1000 }];
        });
      }),
    );
    return sets.flat();
  },
};

export const SITES: readonly Site[] = [INFERENCEX, SPHERON, FASTGPU];

/** Middle value, or the one a share `q` stays under. */
export function quantile(values: readonly number[], q: number): number {
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.min(sorted.length - 1, Math.floor(q * sorted.length))] as number;
}

/** Requests worked out for a run: several for each client, no more than settle the middle value. */
const REQUESTS = 600;

/** Milliseconds a word takes by the calculation; undefined when the model does not fit that card. */
export function computed(run: Run, m: ReadModel, kernels: readonly CardKernels[]): number | undefined {
  const k = measuredFor(run.gpu, kernels);
  const weights = weightsPerGpu(m.planner.tensors, m.planner.shape, { tp: run.cards });
  const r = k && cardRoom(m.planner, weights, run.gpu, { tp: run.cards, elem: run.kv === 'fp8' ? 1 : 2 });
  if (!k || !r?.room) return undefined;
  const random = randomFrom(1);
  const length = (tokens: number) => Math.max(2, Math.floor(tokens * (run.least + (1 - run.least) * random())));
  const clients = Math.round(run.clients);
  const requests: Request[] = Array.from({ length: Math.max(clients, Math.min(6 * clients, REQUESTS)) }, () => ({ prompt: length(run.prompt), cached: 0, answer: length(run.answer) }));
  const s = simulate({ cost: stepCost(k, run.gpu, m.speed, run.cards, run.kv), room: r.room, stepTokens: r.limits.batchedTokens, requests: r.limits.maxSeqs }, requests, clients);
  return quantile(requests.map((q, i) => ((s.done[i] as number) - (s.first[i] as number)) / (q.answer - 1) / 1000), 0.5);
}

/** The misses of the time per word on one site's runs, as shares of the measured one. */
export interface SiteMiss {
  site: string;
  page: string;
  /** The day they were worked out. */
  on: string;
  runs: number;
  models: number;
  cards: number;
  /** Half of the runs are nearer than `typical`, eight in ten nearer than `wide`. */
  typical: number;
  wide: number;
  /** Middle of measured over computed: above 1 the servers are slower than computed. */
  ratio: number;
}

/** A measured run with the model it was made on. */
export interface Case {
  site: Site;
  run: Run;
  model: ReadModel;
}

/** Measured over computed, for each run that can be worked out. */
export interface Miss {
  site: Site;
  run: Run;
  ratio: number;
}

export const missesOf = (cases: readonly Case[], kernels: readonly CardKernels[]): Miss[] =>
  cases.flatMap(({ site, run, model }) => {
    const ms = computed(run, model, kernels);
    return ms === undefined ? [] : [{ site, run, ratio: run.msPerToken / ms }];
  });

/** How far a computed time is from the measured one, as a share of it. */
export const off = (m: Miss): number => Math.abs(1 / m.ratio - 1);

/** The misses site by site. */
export function bySite(misses: readonly Miss[], on: string): SiteMiss[] {
  return SITES.flatMap((site) => {
    const own = misses.filter((m) => m.site === site);
    if (own.length === 0) return [];
    const kinds = (of: (r: Run) => string) => new Set(own.map((m) => of(m.run))).size;
    const share = (v: number) => Number(v.toFixed(3));
    return [{ site: site.name, page: site.page, on, runs: own.length, models: kinds((r) => r.repo), cards: kinds((r) => r.gpu.id), typical: share(quantile(own.map(off), 0.5)), wide: share(quantile(own.map(off), 0.8)), ratio: share(quantile(own.map((m) => m.ratio), 0.5)) }];
  });
}

export interface CheckDeps {
  get: typeof fetch;
  gpus: readonly Gpu[];
  /** The hub a model is read from, and its name there; undefined when no site has it. */
  hubFor(repo: string): Promise<{ hub: HubClient; repo: string } | undefined>;
}

/** The runs of every site, a model at a time: each step is short, so that a small machine can go on answering in between. */
export async function* measuredCases(d: CheckDeps): AsyncGenerator<Case[], void, void> {
  const runs = (await Promise.all(SITES.map(async (site) => (await site.runs(d.get, d.gpus).catch(() => [])).map((run) => ({ site, run }))))).flat();
  for (const repo of new Set(runs.map((r) => r.run.repo))) {
    const at = await d.hubFor(repo).catch(() => undefined);
    const model = at && (await readModel(at.hub, at.repo).catch(() => undefined));
    yield model ? runs.filter((r) => r.run.repo === repo).map((r) => ({ ...r, model })) : [];
  }
}
