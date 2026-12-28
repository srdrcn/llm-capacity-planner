/**
 * One model as the page needs it: what it is and, for every card, the ways to run it there, each with the time of a step
 * condensed to a few numbers (kernels/cost.ts) and the memory left for conversations (planner/room.ts). Nothing in it
 * depends on the people or on the number of cards: those the page works out by itself (src/sizing), at every change.
 */
import { readRemoteModel } from '../cli/model';
import { AppError, errorMessage } from '../contract/errors';
import { HubClient } from '../hub/client';
import { repoLayout } from '../hub/formats';
import { stepCost, type SpeedShape } from '../kernels/cost';
import { isCard, measuredFor, type Kernels } from '../kernels/package';
import type { CardKernels } from '../kernels/tables';
import { chatTemplateOf } from '../model/hf-config';
import { CACHE_BYTES, type CacheFormat } from '../model/vllm-kv';
import { weightsPerGpu, type WeightsPerGpu } from '../model/weights-exact';
import { archOf, matrixRepo } from '../planner/compat';
import { checkLayout } from '../planner/hardware';
import { plannerModel, speedShapeOf } from '../planner/model';
import { compatOf } from '../planner/plan';
import { cardRoom } from '../planner/room';
import type { Way } from '../sizing/size';
import type { Card } from './cards';
import type { Engine } from './live';
import type { Checkpoint, Recipe, Word } from './recipe';
import type { ModelSource } from './sources';

export interface ModelInfo {
  id: string;
  /** The name asked for, when its publisher's FP8 version was taken instead. */
  asked: string;
  /** The site it was read from: its name, and which one it is. */
  source: string;
  hub: ModelSource['id'];
  page: string;
  /** Weight format: bf16, fp8, nvfp4, mxfp4, int4, int8. */
  format: string;
  family: string;
  /** Billions of parameters on the cards, and those a word passes through (fewer with experts). */
  paramsB: number;
  activeB: number;
  /** Longest conversation the model takes, tokens. */
  maxTokens?: number;
  /** It reads images too. */
  vision: boolean;
  /** It thinks before it answers unless told otherwise. */
  thinks: boolean;
  /** Word tables the engine keeps in the server's own memory, GB (0 for most models). */
  hostGB: number;
  /** Size of its files, GB. */
  filesGB: number;
  engine: 'vLLM';
  /** Whether the latest release of the engine lists this kind of model; undefined when its list could not be read. */
  listed?: { version: string; known: boolean };
  /** The compatibility matrix has rules for this model. */
  compatChecked: boolean;
  /** What the engine's team published about it: the page, the day of its last change, the first release it is for, where they ran it, whether with a helper that guesses words ahead. */
  recipe?: Pick<Recipe, 'page' | 'updated' | 'from' | 'tried' | 'drafts'>;
  /** Checkpoints of the same model that take less memory, by the names their publishers gave them. */
  lighter?: Checkpoint[];
}

/** One way to run the model on a card, and what the memory of each card holds, bytes. */
export interface CardWay extends Way {
  weights: number;
  kept: number;
}

export interface CardAnswer {
  id: string;
  name: string;
  memoryGB: number;
  segment: Card['gpu']['segment'];
  link: Card['gpu']['link'];
  priceUsd: number;
  powerW: number;
  soldIn: number;
  rent?: Card['rent'];
  proposed: boolean;
  /** Most cards in one server. */
  perServer: number;
  /** Bytes of its memory the engine sees. */
  memory: number;
  /** The card whose measurements give the step times: itself, or the nearest one of its generation. */
  measured?: { name: string; own: boolean };
  ways: CardWay[];
  /** Why there is no way: the engine does not run the model there, it does not fit, or no card of the generation was measured. */
  blocked?: 'engine' | 'memory' | 'unmeasured';
  /** The engine runs the model there by a slower or less tried way (`notes`: its own words, in English). */
  partial: boolean;
  notes: string[];
  /** The engine's team ran the model on this card (`own`), or on this one of its generation. */
  tried?: Word['tried'];
  /** What that team puts in the start command there: other files of the same model, before it, after it, and for its way of keeping conversations. */
  start?: Pick<Word, 'env' | 'args' | 'cache'> & { id?: string };
}

export interface ModelAnswer {
  model: ModelInfo;
  /** NVIDIA's measurements the step times come from. */
  kernels: Pick<Kernels, 'version' | 'published'>;
  cards: CardAnswer[];
}

export type Problem = 'bad-request' | 'not-found' | 'gated' | 'unreadable' | 'unsized' | 'unreachable';
export type ModelResult = { ok: true; answer: ModelAnswer } | { ok: false; problem: Problem; detail: string };

/** Repo id ("Qwen/Qwen3-32B"), as the page's lists give it. */
const REPO = /^(?!\.+\/)[\w.-]+\/(?!\.+$)[\w.-]+$/;

/** A model read from a hub: what the memory and the speed are worked out from. */
export interface ReadModel {
  planner: ReturnType<typeof plannerModel>;
  speed: SpeedShape;
  /** What its settings call the kind of model it is ("Qwen3ForCausalLM"). */
  kind?: string;
  template?: string;
  fileBytes: number;
}

export async function readModel(hub: HubClient, repo: string): Promise<ReadModel> {
  const [info, files] = await Promise.all([hub.info(repo), hub.files(repo)]);
  const variant = repoLayout(files, { name: repo, tags: info.tags }).safetensors[0];
  if (!variant) throw new AppError('MODEL_INVALID', `${repo} has no safetensors weights`);
  const at = (name: string) => variant.files.find((f) => f.path === (variant.dir ? `${variant.dir}/${name}` : name))?.path;
  const [tokenizer, jinja] = [at('tokenizer_config.json'), at('chat_template.jinja')];
  const [remote, settings, written] = await Promise.all([
    readRemoteModel(hub, repo, 'main', variant),
    tokenizer ? hub.json(repo, tokenizer).catch(() => undefined) : undefined,
    jinja ? hub.text(repo, jinja).catch(() => undefined) : undefined,
  ]);
  const planner = plannerModel(remote.config, remote.facts, remote.shape, remote.tensors, matrixRepo(repo));
  const template = chatTemplateOf(settings, written);
  const { architectures } = remote.config as { architectures?: unknown };
  const kind: unknown = Array.isArray(architectures) ? architectures[0] : undefined;
  return { planner, speed: speedShapeOf(remote.config, planner), fileBytes: remote.fileBytes, ...(typeof kind === 'string' ? { kind } : {}), ...(template === undefined ? {} : { template }) };
}

/** A template's own setting for thinking when the request names none: "off". */
const OFF = /\b(enable_thinking|thinking|thinking_option|reasoning_effort)\b[^%{}]*?(=|\bdefault\()\s*(false|'none'|'off')/i;

/**
 * Whether a model thinks before it answers when it is not told either way, by the template its conversations are written
 * with. Without one (DeepSeek V4 and Qwen4 bring a program instead) a model named for following instructions does not,
 * any other is taken to.
 */
export function thinksBy(repo: string, template?: string): boolean {
  if (template === undefined) return !/instruct/i.test(repo);
  return /think|reasoning_effort/i.test(template) && !OFF.test(template);
}

/** Cards one copy of the model is split over. */
const SPLITS = [1, 2, 4, 8] as const;

/** Five digits hold all there is to say of a measurement, and keep the answer small. */
function short<T>(v: T): T {
  if (typeof v === 'number') return Number(v.toPrecision(5)) as T;
  if (Array.isArray(v)) return v.map(short) as T;
  return v !== null && typeof v === 'object' ? (Object.fromEntries(Object.entries(v).map(([k, x]) => [k, short(x)])) as T) : v;
}

const MIB = 1024 * 1024;

/** `filesFor`: the name of the files the engine's team uses on a card in place of these, when they are others. */
function cardAnswer(card: Card, m: ReadModel, weights: (tp: number) => WeightsPerGpu, kernels: readonly CardKernels[], recipe: Recipe | undefined, filesFor: (word: Word) => string | undefined): CardAnswer {
  const { gpu } = card;
  const { planner } = m;
  const k = measuredFor(gpu, kernels);
  const own = k !== undefined && isCard(k.system, gpu.name);
  const perServer = Math.max(gpu.maxPerServer as number, own ? (k.perServer ?? 0) : 0);
  const engine = (kvCache: 'auto' | 'fp8') => compatOf(planner, { engine: 'vllm', kvCache }, gpu.id, false);
  const rules = engine('auto');
  // Who ran it there knows more than the rules, but not of a checkpoint they did not run.
  const word = recipe?.on(gpu);
  const compat = word?.tried && (recipe?.exact || rules?.status !== 'does-not-start') ? undefined : rules;
  const files = word && filesFor(word);
  const answer: CardAnswer = {
    id: gpu.id,
    name: gpu.name,
    memoryGB: gpu.nominalGB,
    segment: gpu.segment,
    link: gpu.link,
    priceUsd: card.priceUsd,
    powerW: card.powerW,
    soldIn: card.soldIn,
    ...(card.rent ? { rent: card.rent } : {}),
    proposed: card.proposed,
    perServer,
    memory: gpu.cudaMiB.min * MIB,
    ...(k ? { measured: { name: k.system, own } } : {}),
    ways: [],
    partial: compat !== undefined && compat.status !== 'ok',
    notes: compat && compat.reason ? [compat.reason] : [],
    ...(word?.tried ? { tried: word.tried } : {}),
    ...(word && (files || word.env.length > 0 || word.args.length > 0 || word.cache) ? { start: { ...(files ? { id: files } : {}), env: word.env, args: word.args, ...(word.cache ? { cache: word.cache } : {}) } } : {}),
  };
  if (word?.refused || compat?.status === 'does-not-start') return { ...answer, blocked: 'engine' };
  if (!k) return { ...answer, blocked: 'unmeasured' };
  // The FP8 cache is offered only where the engine's own code was seen to have it for this kind of attention, or its team uses it.
  const formats = new Set<CacheFormat>(['bf16']);
  if (engine('fp8')?.details.some((d) => d.feature.startsWith('kv:') && d.status === 'ok')) formats.add('fp8');
  if (word?.cache) formats.add(word.cache.format);
  for (const tp of SPLITS) {
    if (tp > perServer || checkLayout({ gpu, count: tp, tp, pp: 1 }, planner.parallel, false).blockers.length > 0) continue;
    const w = weights(tp);
    for (const cache of formats) {
      const keys = word?.cache?.format === cache ? word.cache.keys : undefined;
      const r = cardRoom(planner, w, gpu, { tp, elem: CACHE_BYTES[cache], server: archOf(gpu.id) === 'sm100', ...(keys === undefined ? {} : { keys }) });
      if (!r.room) continue;
      // The 4-bit cache was not measured by itself: on servers that ran with it, the usual one's times are the nearer.
      answer.ways.push(short({ tp, cache, cost: stepCost(k, gpu, m.speed, tp, cache === 'fp8' ? 'fp8' : 'bfloat16'), room: r.room, least: r.least, weights: r.weights, kept: r.kept, stepTokens: r.limits.batchedTokens, requests: r.limits.maxSeqs }));
    }
  }
  return answer.ways.length ? answer : { ...answer, blocked: 'memory' };
}

/** Names that already say how the weights are stored. */
const STORED = /fp8|int[48]|nvfp4|mxfp[48]|awq|gptq|bf16|[48]bit/i;

/**
 * The model to size: its publisher's own FP8 version when there is one (half the memory, practically the same answers),
 * else the model itself, as also when its own files are as small already. Undefined when the site does not have it.
 */
async function smaller(source: ModelSource, hub: HubClient, asked: string): Promise<string | undefined> {
  const fp8Of = (repo: string) => (STORED.test(repo) ? Promise.resolve(undefined) : source.locate(`${repo}-FP8`).catch(() => undefined));
  // Both at once: most models are asked for by their publisher's own name.
  const [real, guess] = await Promise.all([source.locate(asked), fp8Of(asked)]);
  if (real === undefined || STORED.test(real)) return real;
  const fp8 = real === asked ? guess : await fp8Of(real);
  const storedSmall = async () => Boolean(((await hub.json(real, 'config.json').catch(() => undefined)) as { quantization_config?: unknown } | undefined)?.quantization_config);
  return fp8 === `${real}-FP8` && !(await storedSmall()) ? fp8 : real;
}

/** Bits a value takes in the formats that store it in fewer than usual. */
const BITS = new Map([['fp8', 8], ['mxfp8', 8], ['int8', 8], ['nvfp4', 4], ['mxfp4', 4], ['fp4', 4], ['int4', 4]]);
/** Checkpoints offered beside the model: more would only repeat them. */
const LIGHTER = 2;

/** The recipe's checkpoints in those formats that can be read from the site, and the names they have there. */
async function namesOn(source: ModelSource, all: readonly Checkpoint[]): Promise<Map<Checkpoint, string>> {
  const small = all.filter((c) => BITS.has(c.format));
  const names = await Promise.all(small.map((c) => source.locate(c.id).catch(() => undefined)));
  return new Map(small.flatMap((c, i) => (names[i] === undefined ? [] : [[c, names[i]]])));
}

/** Those that store the model in fewer bits than it is, one of each kind. */
const lighterThan = (format: string, all: readonly Checkpoint[]): Checkpoint[] => {
  const fewer = all.filter((c) => (BITS.get(c.format) as number) < (BITS.get(format) ?? 16));
  return fewer.filter((c, i) => fewer.findIndex((o) => o.format === c.format) === i).slice(0, LIGHTER);
};

const PROBLEMS: Partial<Record<AppError['code'], Problem>> = { HF_GATED: 'gated', HF_RATE_LIMITED: 'unreachable', NETWORK: 'unreachable' };
/** The most useful of several sites' failures comes first. */
const WORTH: Problem[] = ['unsized', 'unreadable', 'gated', 'unreachable', 'not-found'];

export interface ModelDeps {
  sources: readonly ModelSource[];
  cards: readonly Card[];
  kernels: Kernels;
  engine: Engine | undefined;
  /** Reads a site's files (the server puts its cache in it). */
  files(source: ModelSource): typeof fetch;
  /** What the engine's team says of a model, by its names (recipe.ts). */
  recipe?(names: readonly string[]): Promise<Recipe | undefined>;
}

export const hubOf = (source: ModelSource, get: typeof fetch): HubClient => new HubClient({ fetch: get, baseUrl: source.baseUrl, getToken: () => source.env.HF_TOKEN });

/** The answer for a model, read from the first site that has it. */
export async function modelAnswer(asked: string, deps: ModelDeps): Promise<ModelResult> {
  if (!REPO.test(asked) || asked.length > 200) return { ok: false, problem: 'bad-request', detail: `not a model's name: ${asked.slice(0, 200)}` };
  const failures: { problem: Problem; detail: string }[] = [];
  for (const source of deps.sources) {
    const hub = hubOf(source, deps.files(source));
    let id: string | undefined;
    try {
      id = await smaller(source, hub, asked);
    } catch (e) {
      failures.push({ problem: 'unreachable', detail: `${source.name}: ${errorMessage(e)}` });
      continue;
    }
    if (id === undefined) {
      failures.push({ problem: 'not-found', detail: `${source.name}: ${asked}` });
      continue;
    }
    try {
      const said = deps.recipe?.([id, asked]);
      const [m, recipe, there] = await Promise.all([readModel(hub, id), said, Promise.resolve(said).then((r) => namesOn(source, r?.checkpoints ?? []))]);
      const { profile, shape, tensors, facts, parallel, family } = m.planner;
      // Without the experts a word passes through, the speed would be a guess.
      if (m.speed.matrices.layers.length === 0 || (profile.experts > 0 && profile.expertsPerToken === 0)) return { ok: false, problem: 'unsized', detail: `${id}: its settings do not say what a word passes through` };
      const splits = new Map<number, WeightsPerGpu>();
      const weights = (tp: number) => {
        const w = splits.get(tp) ?? weightsPerGpu(tensors, shape, { tp });
        splits.set(tp, w);
        return w;
      };
      const lighter = lighterThan(parallel.weights, [...there.keys()]);
      // On some cards the engine's team uses other files of the model, no larger and no smaller than these.
      const filesFor = ({ instead }: Word): string | undefined => {
        const name = instead && BITS.get(instead.format) === BITS.get(parallel.weights) ? [...there].find(([c]) => c.id === instead.id)?.[1] : undefined;
        return name === id ? undefined : name;
      };
      const model: ModelInfo = {
        id,
        asked,
        source: source.name,
        hub: source.id,
        page: source.page(id),
        format: parallel.weights,
        family,
        paramsB: short((profile.totalParams - profile.tableParams) / 1e9),
        activeB: short(profile.activeParams / 1e9),
        ...(facts.contextLength === undefined ? {} : { maxTokens: facts.contextLength }),
        vision: weights(1).visionBytes > 0,
        thinks: thinksBy(id, m.template),
        hostGB: short(weights(1).hostBytes / 1e9),
        filesGB: short(m.fileBytes / 1e9),
        engine: 'vLLM',
        ...(m.kind !== undefined && deps.engine?.kinds ? { listed: { version: deps.engine.version, known: deps.engine.kinds.has(m.kind) } } : {}),
        compatChecked: compatOf(m.planner, { engine: 'vllm', kvCache: 'auto' }, (deps.cards[0] as Card).gpu.id, false) !== undefined,
        ...(recipe ? { recipe: { page: recipe.page, tried: recipe.tried, ...(recipe.drafts ? { drafts: recipe.drafts } : {}), ...(recipe.updated ? { updated: recipe.updated } : {}), ...(recipe.from ? { from: recipe.from } : {}) } } : {}),
        ...(lighter.length > 0 ? { lighter } : {}),
      };
      const { version, published, cards } = deps.kernels;
      return { ok: true, answer: { model, kernels: { version, published }, cards: deps.cards.map((c) => cardAnswer(c, m, weights, cards, recipe, filesFor)) } };
    } catch (e) {
      failures.push({ problem: (e instanceof AppError && PROBLEMS[e.code]) || 'unreadable', detail: `${source.name}: ${errorMessage(e)}` });
    }
  }
  const worst = failures.sort((a, b) => WORTH.indexOf(a.problem) - WORTH.indexOf(b.problem))[0] as (typeof failures)[number];
  return { ok: false, ...worst };
}
