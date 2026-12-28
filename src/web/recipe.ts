/**
 * What vLLM's own team says about a model: the cards they ran it on, how it keeps its conversations there, what it wants
 * in its start command, and its smaller checkpoints. They publish it as files (recipes.vllm.ai, Apache-2.0), read live,
 * one model at a time. Nothing depends on it: without it the compatibility matrix speaks alone.
 *
 * It comes from outside and part of it ends in a command people paste into a shell: only settings on the lists below are
 * taken, and only plain words as their values.
 */
import type { CompatArch } from '../contract/compat';
import type { CacheFormat } from '../model/vllm-kv';
import { archOf } from '../planner/compat';
import type { Gpu } from '../planner/hardware';

export const RECIPES = 'https://recipes.vllm.ai';
/** Nobody waits longer than this for it. */
const PATIENCE_MS = 5000;

/** A card or a machine as the recipes name it ("rtx_pro_6000_4x"). */
interface Profile {
  key: string;
  name: string;
  generation: string;
  /** Its chip as the recipes write it ("sm90"), and the generation of our matrix. */
  chip: string;
  arch: CompatArch | null;
}

/** The models that have a recipe, and the NVIDIA hardware recipes speak of. */
export interface RecipeList {
  ids: string[];
  profiles: Profile[];
}

/** What a recipe says of one card. */
export interface Word {
  /** They ran the model from end to end on this card (`own`), or on this one of its generation. */
  tried?: { name: string; own: boolean };
  /** They saw that it does not run there. */
  refused: boolean;
  /** How it keeps conversations there, when not in the engine's usual way: the settings, and the bytes a search key's value takes. */
  cache?: { format: CacheFormat; keys?: number; args: string[] };
  /** The checkpoint of the model they keep for this kind of card, where they name one. */
  instead?: Checkpoint;
  /** For the start command: what comes before it, and more settings. */
  env: string[];
  args: string[];
}

/** Files of a model, and how its weights are stored in them. */
export interface Checkpoint {
  id: string;
  format: string;
}

export interface Recipe {
  id: string;
  page: string;
  /** It is about the very checkpoint asked for, not another of the same model. */
  exact: boolean;
  /** Day of its last change. */
  updated?: string;
  /** The first release of the engine that runs the model. */
  from?: string;
  /** NVIDIA hardware they ran it on. */
  tried: string[];
  /** Checkpoints of the same model they list for NVIDIA cards. */
  checkpoints: Checkpoint[];
  /** They also show how to let a small helper guess words ahead for the model to check ("speculative decoding"). */
  drafts?: true;
  on(gpu: Pick<Gpu, 'id' | 'name'>): Word;
}

type Json = Record<string, unknown>;
const obj = (v: unknown): Json => (v !== null && typeof v === 'object' && !Array.isArray(v) ? (v as Json) : {});
const list = (v: unknown): unknown[] => (Array.isArray(v) ? v : []);
const str = (v: unknown): string | undefined => (typeof v === 'string' ? v : undefined);

const REPO = /^[\w-][\w.-]*\/[\w-][\w.-]*$/;
const nameOf = (repo: string) => repo.slice(repo.lastIndexOf('/') + 1).toLowerCase();

async function read(get: typeof fetch, path: string): Promise<unknown> {
  const res = await get(`${RECIPES}${path}`, { signal: AbortSignal.timeout(PATIENCE_MS) });
  if (!res.ok) throw new Error(`${RECIPES}${path}: HTTP ${res.status}`);
  return res.json();
}

/** "sm120" is compute capability 12.0. */
const archBy = (chip: string): CompatArch | null => archOf(chip.replace(/^sm(\d+)(\d)$/, '$1.$2'));

export async function recipeList(get: typeof fetch): Promise<RecipeList> {
  const [models, taxonomy] = await Promise.all([read(get, '/models.json'), read(get, '/taxonomy.json')]);
  const ids = list(models).flatMap((m) => {
    const id = str(obj(m).hf_id);
    return id && REPO.test(id) ? [id] : [];
  });
  const profiles = Object.entries(obj(obj(taxonomy).hardware_profiles)).flatMap(([key, v]) => {
    const p = obj(v);
    const chip = str(p.compute_arch) ?? '';
    return p.brand === 'NVIDIA' ? [{ key, name: str(p.display_name) ?? key, generation: str(p.generation) ?? '', chip, arch: archBy(chip) }] : [];
  });
  if (ids.length === 0 || profiles.length === 0) throw new Error(`${RECIPES}: nothing usable in its lists`);
  return { ids, profiles };
}

/** Whether a list of cards has this one, by its name or by its chip ("arch:sm90"); one that is left out has every card. */
const lists = (cards: unknown, p: Profile): boolean => !Array.isArray(cards) || cards.includes(p.key) || cards.includes(`arch:${p.chip}`);

/** Whether a profile is this card, whatever their number: "rtx_pro_6000_4x" is the RTX PRO 6000. */
function isIt(key: string, card: string): boolean {
  const words = card.toLowerCase().split(/[^a-z0-9]+/);
  return key.replace(/_\d+x$/, '').split('_').every((w) => words.includes(w));
}

/** Settings of attention, which come one by one (`--attention-config.backend X`) or together (`--attention-config '{"backend": "X"}'`). */
const ATTENTION = '--attention-config';

/** The settings of several lists of words, the later ones on top: `--flag value`, `--flag=value` or `--flag` alone. */
function settings(lists: unknown[]): Map<string, string | undefined> {
  const out = new Map<string, string | undefined>();
  const set = (flag: string, value: string | undefined) => out.set(flag.replaceAll('_', '-'), value);
  for (const l of lists) {
    const words = list(l).map(String);
    words.forEach((word, i) => {
      const m = /^(--[^=]+)(?:=(.*))?$/s.exec(word);
      if (!m) return;
      const next = words[i + 1];
      const [flag, value] = [m[1] as string, m[2] ?? (next?.startsWith('--') ? undefined : next)];
      set(flag, value);
      if (flag.replaceAll('_', '-') === ATTENTION) for (const [k, v] of Object.entries(together(value))) set(`${ATTENTION}.${k}`, String(v));
    });
  }
  return out;
}

function together(value: string | undefined): Json {
  try {
    return obj(JSON.parse(value as string));
  } catch {
    return {};
  }
}

/** Settings with a value that a start command takes from a recipe: they change neither the memory nor the speed. */
const PLAIN = /^\w[\w.-]*$/;
const TAKEN = new Map([
  ['--tokenizer-mode', PLAIN],
  ['--config-format', PLAIN],
  ['--load-format', /^mistral$/],
  ['--chat-template-content-format', PLAIN],
  ['--reasoning-parser', PLAIN],
  ['--tool-call-parser', PLAIN],
]);
/** Where a parser comes in a file of its own, which nobody has yet. */
const PLUGINS = new Map([['--reasoning-parser', '--reasoning-parser-plugin'], ['--tool-call-parser', '--tool-parser-plugin']]);
/** Loading a large model takes longer than the engine waits by itself. */
const TIMEOUT = 'VLLM_ENGINE_READY_TIMEOUT_S';

function argsOf(s: Map<string, string | undefined>): string[] {
  const taken = new Map([...TAKEN].flatMap(([flag, fits]) => {
    const value = s.get(flag);
    return value !== undefined && fits.test(value) && !s.has(PLUGINS.get(flag) ?? '') ? [[flag, `${flag} ${value}`]] : [];
  }));
  if (s.has('--trust-remote-code')) taken.set('--trust-remote-code', '--trust-remote-code');
  // The engine wants to know which parser.
  if (s.has('--enable-auto-tool-choice') && taken.has('--tool-call-parser')) taken.set('--enable-auto-tool-choice', '--enable-auto-tool-choice');
  return [...taken.values()];
}

const CACHES = new Map<string, CacheFormat>([['fp8', 'fp8'], ['fp8_e4m3', 'fp8'], ['fp8_ds_mla', 'fp8'], ['nvfp4', 'nvfp4'], ['nvfp4_ds_mla', 'nvfp4']]);
/** Bytes a value of a search key takes, by its format. */
const KEYS = new Map([['fp8', 1], ['nvfp4', 0.5625], ['mxfp4', 0.53125]]);
/** What a format of the conversations was run with, and may not start without: the search keys' format, the queries', the kernels. */
const BESIDE = [`${ATTENTION}.indexer_kv_dtype`, `${ATTENTION}.use_prefill_query_quantization`, `${ATTENTION}.mla_prefill_backend`, `${ATTENTION}.backend`, '--attention-backend'];

function cacheOf(s: Map<string, string | undefined>): Word['cache'] {
  const dtype = s.get('--kv-cache-dtype') ?? '';
  const format = CACHES.get(dtype);
  if (!format) return undefined;
  const beside = BESIDE.flatMap((flag) => {
    const value = s.get(flag.replaceAll('_', '-'));
    return value !== undefined && PLAIN.test(value) ? [`${flag} ${value}`] : [];
  });
  const keys = KEYS.get(s.get(`${ATTENTION}.indexer-kv-dtype`) ?? '');
  return { format, ...(keys ? { keys } : {}), args: [`--kv-cache-dtype ${dtype}`, ...beside] };
}

/** The files a variant of a recipe is for; undefined for the model's own. */
function filesOf(variant: unknown): Checkpoint | undefined {
  const { model_id: id, precision } = obj(variant);
  return typeof id === 'string' && REPO.test(id) && typeof precision === 'string' ? { id, format: precision } : undefined;
}

function recipeOf(id: string, raw: Json, whole: Json, profiles: readonly Profile[]): Omit<Recipe, 'exact'> {
  const [meta, model, variants] = [obj(raw.meta), obj(raw.model), Object.values(obj(raw.variants)).map(obj)];
  const [sisters, usual] = [obj(whole.variants), obj(obj(whole.meta).default_variant)];
  const own = variants.find((v) => nameOf(str(v.model_id) ?? id) === nameOf(id)) ?? {};
  const hardware = obj(meta.hardware);
  const says = (p: Profile) => (lists(own.supported_hardware, p) ? hardware[p.key] : undefined);
  const ran = profiles.filter((p) => says(p) === 'verified');
  const [updated, from] = [str(meta.date_updated), str(model.min_vllm_version)];
  return {
    id,
    page: `${RECIPES}/${id}`,
    ...(updated && /^\d{4}-\d\d-\d\d$/.test(updated) ? { updated } : {}),
    ...(from && /^\d+(\.\d+)+$/.test(from) ? { from } : {}),
    tried: [...new Set(ran.map((p) => p.name))],
    checkpoints: Object.values(sisters).flatMap((v) => (profiles.some((p) => lists(obj(v).supported_hardware, p)) ? (filesOf(v) ?? []) : [])),
    ...(obj(raw.features).spec_decoding === undefined ? {} : { drafts: true }),
    on(gpu) {
      const arch = archOf(gpu.id);
      const kin = arch === null ? [] : profiles.filter((p) => p.arch === arch);
      const mine = kin.filter((p) => isIt(p.key, gpu.name));
      const best = [...mine, ...kin].find((p) => ran.includes(p));
      const keys = ['nvidia', kin[0]?.generation ?? '', ...mine.map((p) => p.key).filter((k) => !/_\d+x$/.test(k))];
      const over = (of: Json, what: string) => keys.map((k) => obj(obj(of.hardware_overrides)[k])[what]);
      const features = ['tool_calling', 'reasoning'].map((f) => obj(obj(raw.features)[f]));
      const s = settings([model.base_args, ...over(raw, 'extra_args'), own.base_args, own.extra_args, ...over(own, 'extra_args'), ...features.flatMap((f) => [f.args, ...over(f, 'args')])]);
      const timeout = [model.base_env, ...over(raw, 'extra_env'), own.extra_env, ...over(own, 'extra_env')].map((e) => Number(obj(e)[TIMEOUT])).filter((n) => Number.isInteger(n) && n > 0);
      // Of a generation the recipe does not speak of, nothing about its caches is known. They are the model's, whatever checkpoint of it runs.
      const cache = kin.some((p) => hardware[p.key] === 'verified' || hardware[p.key] === 'supported') ? cacheOf(s) : undefined;
      const instead = filesOf(sisters[keys.flatMap((k) => str(usual[k]) ?? []).at(-1) ?? '']);
      return {
        ...(best ? { tried: { name: best.name, own: mine.includes(best) } } : {}),
        refused: !best && mine.some((p) => says(p) === 'unsupported'),
        ...(cache ? { cache } : {}),
        ...(instead ? { instead } : {}),
        env: timeout.length > 0 ? [`${TIMEOUT}=${timeout.at(-1)}`] : [],
        args: argsOf(s),
      };
    },
  };
}

async function oneRecipe(get: typeof fetch, id: string, profiles: readonly Profile[]): Promise<Omit<Recipe, 'exact'>> {
  const raw = obj(await read(get, `/${id}.json`));
  // A checkpoint's own page leaves out its sisters: the model it was made from has them all.
  const from = str(obj(raw.meta).derived_from);
  const whole = from !== undefined && from !== id && REPO.test(from) ? obj(await read(get, `/${from}.json`).catch(() => raw)) : raw;
  return recipeOf(id, raw, whole, profiles);
}

/** The recipe of a checkpoint by its names, the first that has one. Copies of it in other accounts are the same. */
export async function readRecipe(get: typeof fetch, all: RecipeList, names: readonly string[]): Promise<Recipe | undefined> {
  const copies = names.map((n) => all.ids.filter((id) => nameOf(id) === nameOf(n)).sort((a, b) => Number(b === n) - Number(a === n))).find((ids) => ids.length > 0) ?? [];
  const found = (await Promise.all(copies.map((id) => oneRecipe(get, id, all.profiles).catch(() => undefined)))).filter((r) => r !== undefined);
  // An account may keep its copy for other makers' cards only.
  const best = found.find((r) => r.tried.length > 0) ?? found[0];
  return best && { ...best, exact: nameOf(best.id) === nameOf(names[0] as string) };
}
