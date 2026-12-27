/**
 * What to buy for a number of people: the page's questions turned into a load, the planner run on the live cards
 * (cards.ts) with a model read live (sources.ts), and its answer reduced to one recommendation with its reasons.
 *
 * The chain, all of it in the answer so that the page can explain every step:
 *  1. people × requests an hour, and how long an answer takes, give the requests running at once (Little's law), with
 *     the peaks a random arrival makes;
 *  2. the planner gives how many of those one copy of the model holds on each card, by memory and by speed;
 *  3. copies × cards × list price, likely and in the worst case, ranks the cards.
 */
import { z } from 'zod';
import { figuresSchema, type Figures } from '../cli/figures';
import { runPlan, type PlanDeps } from '../cli/run';
import { matrixRepo } from '../planner/compat';
import type { Card } from './cards';
import type { ModelSource } from './sources';

/** What people do with it: how long their requests are, and how often they send one in the busiest hour. */
export const PURPOSES = {
  chat: { perHour: 6, promptTokens: 4_000, maxTokens: 32_000, answerTokens: 1_500, cachedPct: 50 },
  documents: { perHour: 4, promptTokens: 16_000, maxTokens: 64_000, answerTokens: 1_000, cachedPct: 20 },
  code: { perHour: 30, promptTokens: 48_000, maxTokens: 128_000, answerTokens: 800, cachedPct: 80 },
} as const;

/** Tokens a second everyone still gets at the busiest moment: a little faster than people read. */
export const TARGET_TOK_S = 20;

const count = (max: number) => z.number().int().positive().max(max);

export const adviceRequestSchema = z.strictObject({
  /** Repo id ("Qwen/Qwen3-32B"), as the page's lists give it. */
  model: z.string().trim().regex(/^(?!\.+\/)[\w.-]+\/(?!\.+$)[\w.-]+$/).max(200),
  purpose: z.enum(['chat', 'documents', 'code']).default('chat'),
  people: count(1_000_000),
  /** A card the user has or wants (Card.gpu.id). */
  card: z.string().max(100).optional(),
  /** Requests of one person in the busiest hour. */
  perHour: z.number().positive().max(1000).optional(),
  promptTokens: count(1_000_000).optional(),
  maxTokens: count(1_000_000).optional(),
  answerTokens: count(100_000).optional(),
  cachedPct: z.number().min(0).max(95).optional(),
  tokS: z.number().min(1).max(500).optional(),
});
export type AdviceRequest = z.input<typeof adviceRequestSchema>;
type Parsed = z.output<typeof adviceRequestSchema>;

export interface Load {
  people: number;
  perHour: number;
  promptTokens: number;
  maxTokens: number;
  answerTokens: number;
  cachedPct: number;
  tokS: number;
  /** Seconds one request keeps the model busy. */
  answerS: number;
  /** Requests running at once: on average, and at the peaks sized for. */
  average: number;
  peak: number;
}

/** Seconds from sending a request to its first word, counted with the writing time. */
const START_S = 2;
/** Requests arrive at random: 19 moments out of 20 are under the average plus this many of its square roots. */
const PEAK_Z = 1.65;

export function loadOf(r: Parsed): Load {
  const d = PURPOSES[r.purpose];
  const perHour = r.perHour ?? d.perHour;
  const maxTokens = r.maxTokens ?? d.maxTokens;
  const answerTokens = r.answerTokens ?? d.answerTokens;
  const tokS = r.tokS ?? TARGET_TOK_S;
  const answerS = answerTokens / tokS + START_S;
  const average = Math.min(r.people, ((r.people * perHour) / 3600) * answerS);
  return {
    people: r.people,
    perHour,
    promptTokens: Math.min(r.promptTokens ?? d.promptTokens, maxTokens),
    maxTokens,
    answerTokens,
    cachedPct: r.cachedPct ?? d.cachedPct,
    tokS,
    answerS,
    average,
    peak: Math.max(1, Math.min(r.people, Math.ceil(average + PEAK_Z * Math.sqrt(average)))),
  };
}

/** Cards bought for a number of copies of the model. */
interface Purchase {
  copies: number;
  gpus: number;
  servers: number;
  priceUsd: number;
}

export interface Option extends Purchase {
  cardId: string;
  card: string;
  memoryGB: number;
  priceEachUsd: number;
  powerW: number;
  /** Cards one copy of the model runs on. */
  perCopy: number;
  /** Requests one copy holds at once. */
  atOnce: number;
  limitedBy: 'memory' | 'speed';
  /** If the speed estimate is as wrong as it was on models it had not seen; undefined when that says nothing useful. */
  worst?: Purchase;
  /** With one copy more, so that a broken server does not stop the service. */
  spare: Purchase;
  /** Tokens a second of a request alone. */
  aloneTokS: number;
  /** Seconds to the first word at the busiest moment, [quick, slow]. */
  waitS: [number, number];
  /** Memory of one card, GiB. */
  memory: { card: number; weights: number; working: number; talks: number; kept: number; perTalk: number };
  /** The engine runs the model on this card by a slower or less tried way (its own words, in English). */
  partial: boolean;
  notes: string[];
}

export interface Advice {
  model: { id: string; asked: string; source: string; page: string; format: string; family: string; maxTokens?: number; vision: boolean; engine: string; /** The compatibility matrix has rules for this model. */ compatChecked: boolean };
  load: Load;
  best?: Option;
  /** Every card that works, best first (`best` included). */
  options: Option[];
  /** The card asked for does not appear in the options. */
  cardMissing: boolean;
}

export type AdviceProblem = 'bad-request' | 'not-found' | 'gated' | 'unreadable' | 'unreachable';
export type AdviceResult = { ok: true; advice: Advice } | { ok: false; problem: AdviceProblem; detail: string };

const planSchema = z.object({
  model: z.object({ repo: z.string(), format: z.string(), family: z.string(), modelMaxContext: z.number().optional(), hasVision: z.boolean(), compatChecked: z.boolean() }),
  rows: z.array(figuresSchema),
});
type Plan = z.output<typeof planSchema>;

/** A card the engine supports only in part, or a split it was not tried with, must be this much cheaper to come first. */
const DOUBT = 1.25;

const isPartial = (r: Figures) => r.compat.notes.some((n) => /^(partly supported|engine support on this card not verified|pipeline parallelism not verified)/.test(n));

function purchase(copies: number, group: number, card: Card): Purchase {
  const perServer = Math.max(1, Math.floor((card.gpu.maxPerServer as number) / group));
  return { copies, gpus: copies * group, servers: Math.ceil(copies / perServer), priceUsd: copies * group * card.priceUsd };
}

function optionOf(r: Figures, card: Card, load: Load): Option | undefined {
  const q = r.requests;
  if (r.replicas !== 1 || r.verdict !== 'fits' || r.compat.status === 'does-not-start' || !q || q.likely < 1) return undefined;
  const copies = Math.ceil(load.peak / q.likely);
  const alone = r.single as { min: number; max: number };
  const talks = Math.max(0, r.engineGiB.min - r.weights.value - r.fixed.max);
  return {
    cardId: card.gpu.id,
    card: card.gpu.name,
    memoryGB: card.gpu.nominalGB,
    priceEachUsd: card.priceUsd,
    powerW: card.powerW,
    perCopy: r.count,
    atOnce: q.likely,
    limitedBy: q.limitedBy === 'memory' || q.limitedBy === 'none' ? 'memory' : 'speed',
    ...purchase(copies, r.count, card),
    ...(q.guaranteed > 0 ? { worst: purchase(Math.ceil(load.peak / q.guaranteed), r.count, card) } : {}),
    spare: purchase(copies + 1, r.count, card),
    // The middle of the time a word takes: the middle of the speeds would lean to the fast side.
    aloneTokS: 2 / (1 / alone.min + 1 / alone.max),
    waitS: [(r.wait as { min: number }).min, (r.wait as { max: number }).max],
    memory: { card: r.cardGiB, weights: r.weights.value, working: r.fixed.max, talks, kept: Math.max(0, r.cardGiB - r.weights.value - r.fixed.max - talks), perTalk: talks / Math.max(1, q.memory) },
    partial: isPartial(r),
    notes: r.compat.notes,
  };
}

/** Price counted for the worst case when the estimate gives none, times the likely one. */
const NO_WORST = 3;

/**
 * What an option costs with its risk: halfway between the likely price and the one of the worst case. A card that
 * does the job either way comes before one a little cheaper that may turn out to be four.
 */
const rank = (o: Option) => ((o.priceUsd + (o.worst?.priceUsd ?? NO_WORST * o.priceUsd)) / 2) * (o.partial ? DOUBT : 1);

/** The recommendation of a plan: each card by its best way to serve the load, the cards by price and risk (`rank`). */
export function recommend(plan: Plan, cards: readonly Card[], load: Load, asked?: string): Pick<Advice, 'best' | 'options' | 'cardMissing'> {
  const options: Option[] = [];
  for (const card of cards) {
    const ways = plan.rows.filter((r) => r.gpuId === card.gpu.id).flatMap((r) => optionOf(r, card, load) ?? []);
    const best = ways.sort((a, b) => rank(a) - rank(b) || a.perCopy - b.perCopy || b.atOnce - a.atOnce)[0];
    // A card the user named is always shown; the others only when they are proposed ones.
    if (best && (card.proposed || card.gpu.id === asked)) options.push(best);
  }
  options.sort((a, b) => rank(a) - rank(b) || a.gpus - b.gpus);
  const own = options.find((o) => o.cardId === asked);
  const best = own ?? options[0];
  return { ...(best ? { best } : {}), options, cardMissing: asked !== undefined && own === undefined };
}

export interface AdviceDeps {
  sources: readonly ModelSource[];
  cards: readonly Card[];
  plan: Pick<PlanDeps, 'cacheDir' | 'cachePolicy' | 'platform' | 'localGpu'>;
}

/** How a site did while a model was read from it. */
interface Watch {
  gated: boolean;
  failed: boolean;
}

/** The site's fetch, noting refusals and failures (the command only prints them). */
function watched(inner: typeof fetch, w: Watch): typeof fetch {
  return (async (input: Parameters<typeof fetch>[0], init?: RequestInit) => {
    try {
      const res = await inner(input, init);
      if (res.status === 403) w.gated = true;
      if (res.status === 429 || res.status >= 500) w.failed = true;
      return res;
    } catch (e) {
      w.failed = true;
      throw e;
    }
  }) as typeof fetch;
}

async function planOn(source: ModelSource, repo: string, load: Load, deps: AdviceDeps): Promise<Plan | { problem: AdviceProblem; detail: string }> {
  const run = async (maxTokens: number): Promise<Plan | { problem: AdviceProblem; detail: string }> => {
    const said: string[] = [];
    const watch: Watch = { gated: false, failed: false };
    let written: string | undefined;
    const args = ['--engine', 'vllm', '--cache', 'auto', '--json', 'plan.json', '--no-color', '--tokens', String(maxTokens), '--typical-context', String(Math.min(maxTokens, load.promptTokens)), '--output-tokens', String(load.answerTokens), '--prompt-cache', String(load.cachedPct), '--min-tok-s', String(load.tokS)];
    const code = await runPlan([repo, ...args], {
      ...deps.plan,
      fetch: watched(source.fetch, watch),
      baseUrl: source.baseUrl,
      env: source.env,
      knownAs: matrixRepo(repo),
      isTTY: false,
      gpus: deps.cards.map((c) => c.gpu),
      out: (t) => said.push(t),
      writeFile: (_file, content) => {
        written = content;
        return Promise.resolve();
      },
    });
    if (code === 0) return planSchema.parse(JSON.parse(written as string));
    const problem = watch.failed ? 'unreachable' : code === 2 ? 'not-found' : watch.gated ? 'gated' : 'unreadable';
    return { problem, detail: said.join('\n').replace(/^Error: /, '') };
  };
  const first = await run(load.maxTokens);
  // A model with a shorter limit is planned at its own (everything read is cached: no new request).
  const limit = 'rows' in first ? first.model.modelMaxContext : undefined;
  return limit !== undefined && limit < load.maxTokens ? run(limit) : first;
}

/** Names that already say how the weights are stored. */
const STORED = /fp8|int[48]|nvfp4|mxfp[48]|awq|gptq|bf16|[48]bit/i;

/**
 * The model to plan: its publisher's own FP8 version when there is one (half the memory, practically the same answers),
 * else the model itself.
 */
async function smaller(source: ModelSource, asked: string): Promise<string | undefined> {
  const fp8Of = (repo: string) => (STORED.test(repo) ? Promise.resolve(undefined) : source.locate(`${repo}-FP8`).catch(() => undefined));
  // Both at once: most models are asked for by their publisher's own name.
  const [real, guess] = await Promise.all([source.locate(asked), fp8Of(asked)]);
  if (real === undefined || STORED.test(real)) return real;
  const fp8 = real === asked ? guess : await fp8Of(real);
  return fp8 === `${real}-FP8` ? fp8 : real;
}

/** The most useful of several sites' failures comes first. */
const WORTH: AdviceProblem[] = ['unreadable', 'gated', 'unreachable', 'not-found'];

export async function advise(body: unknown, deps: AdviceDeps): Promise<AdviceResult> {
  const parsed = adviceRequestSchema.safeParse(body);
  if (!parsed.success) return { ok: false, problem: 'bad-request', detail: parsed.error.issues.map((i) => `${i.path.join('.') || 'body'}: ${i.message}`).join('; ') };
  const r = parsed.data;
  const load = loadOf(r);
  const failures: { problem: AdviceProblem; detail: string }[] = [];
  for (const source of deps.sources) {
    let plan: Plan | (typeof failures)[number];
    try {
      const id = await smaller(source, r.model);
      plan = id === undefined ? { problem: 'not-found', detail: `${source.name}: ${r.model}` } : await planOn(source, id, load, deps);
    } catch (e) {
      plan = { problem: 'unreachable', detail: `${source.name}: ${(e as Error).message}` };
    }
    if (!('rows' in plan)) {
      failures.push(plan);
      continue;
    }
    const m = plan.model;
    return {
      ok: true,
      advice: {
        model: { id: m.repo, asked: r.model, source: source.name, page: source.page(m.repo), format: m.format, family: m.family, ...(m.modelMaxContext !== undefined ? { maxTokens: m.modelMaxContext } : {}), vision: m.hasVision, engine: 'vLLM', compatChecked: m.compatChecked },
        load,
        ...recommend(plan, deps.cards, load, r.card),
      },
    };
  }
  const worst = [...failures].sort((a, b) => WORTH.indexOf(a.problem) - WORTH.indexOf(b.problem))[0] as (typeof failures)[number];
  return { ok: false, ...worst };
}
