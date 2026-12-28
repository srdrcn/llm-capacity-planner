/**
 * What the web service knows from outside, each kept for a while and read again by itself: the cards, the model
 * suggestions, the engine's latest release and its team's recipes, NVIDIA's kernel measurements and how the calculation
 * does against measured servers. Only answers read live are kept, in memory: when one is too old and its source does not answer, the caller is
 * told so instead of getting the old one. The last two are the calculation itself and its record, not facts about a
 * model or a card: the service starts with the ones it was built with, each with its date.
 */
import accuracyJson from '../../data/accuracy.json';
import kernelsJson from '../../data/kernels.json';
import { currentRevision, readKernels, readRelease, type Kernels } from '../kernels/package';
import { liveCards, type Card } from './cards';
import { quantile } from '../sizing/bench';
import { bySite, measuredCases, missesOf, off, type Case, type Miss, type SiteMiss } from './check';
import { suggest, type Suggestions } from './discover';
import { hubOf } from './model';
import { readRecipe, recipeList, type Recipe, type RecipeList } from './recipe';
import type { ModelSource } from './sources';

const HOUR = 60 * 60 * 1000;
const DAY = 24 * HOUR;

/** A value read again when it is older than its age limit; callers at the same moment share one reading. */
export interface Refreshed<T> {
  get(): Promise<T>;
  /** The value now, without reading: undefined before the first one or when it is too old. */
  peek(): { value: T; readAt: string } | undefined;
}

export function refreshed<T>(read: () => Promise<T>, maxAgeMs: number | ((value: T) => number), now: () => number = Date.now): Refreshed<T> {
  let kept: { value: T; at: number } | undefined;
  let running: Promise<T> | undefined;
  const limit = (value: T) => (typeof maxAgeMs === 'number' ? maxAgeMs : maxAgeMs(value));
  const fresh = () => (kept && now() - kept.at < limit(kept.value) ? kept : undefined);
  return {
    peek: () => {
      const k = fresh();
      return k && { value: k.value, readAt: new Date(k.at).toISOString() };
    },
    get: () => {
      const k = fresh();
      if (k) return Promise.resolve(k.value);
      running ??= read()
        .then((value) => {
          kept = { value, at: now() };
          return value;
        })
        .finally(() => {
          running = undefined;
        });
      return running;
    },
  };
}

/** A release of the engine, and the kinds of model its own list says it runs ("Qwen3ForCausalLM"); undefined when the list could not be read. */
export interface Engine {
  version: string;
  kinds?: ReadonlySet<string>;
}

export interface Live {
  cards: Refreshed<Card[]>;
  suggestions: Refreshed<Suggestions>;
  /** The latest vLLM release; undefined when it could not be read. */
  engine: Refreshed<Engine | undefined>;
  /** What the engine's team says of a model, by its names; undefined when it says nothing or cannot be asked. */
  recipe(names: readonly string[]): Promise<Recipe | undefined>;
  /** The kernel measurements in use. */
  kernels(): Kernels;
  /** How far the calculation was from measured servers, site by site. */
  accuracy(): SiteMiss[];
  /**
   * One small piece of the work that keeps those two up to date; false when nothing is due. Newer kernel measurements
   * are tried on the measured servers first, and used only when they do no worse there than the ones in use.
   */
  upkeep(): Promise<boolean>;
}

export const ENGINE_URL = 'https://pypi.org/pypi/vllm/json';
export const kindsUrl = (version: string): string => `https://raw.githubusercontent.com/vllm-project/vllm/v${version}/vllm/model_executor/models/registry.py`;

async function readEngine(get: typeof fetch): Promise<Engine | undefined> {
  const res = await get(ENGINE_URL);
  const version = res.ok ? ((await res.json()) as { info?: { version?: string } }).info?.version : undefined;
  if (version === undefined) return undefined;
  const list = await get(kindsUrl(version)).then((r) => (r.ok ? r.text() : ''), () => '');
  // A kind it runs is followed by where its code is; one it no longer runs, by the last version that did.
  const kinds = new Set([...list.matchAll(/^ {4}"(\w+)": \(/gm)].map((m) => m[1] as string));
  return { version, ...(kinds.size > 0 ? { kinds } : {}) };
}

/** How much worse newer kernel measurements may do and still be used: less than this is chance. */
const NO_WORSE = 1.1;

/** `files` reads a source's model files (the server puts its cache in it). */
export function liveData(get: typeof fetch, sources: readonly ModelSource[], files: (s: ModelSource) => typeof fetch, now: () => number = Date.now): Live {
  const cards = refreshed(() => liveCards(get), DAY, now);
  // A site that gave nothing is asked again within the hour.
  const recipes = refreshed<RecipeList | undefined>(() => recipeList(get).catch(() => undefined), (value) => (value ? DAY : HOUR), now);
  let kernels = kernelsJson as unknown as Kernels;
  let accuracy = accuracyJson as SiteMiss[];

  let askedAt = Number.NEGATIVE_INFINITY;
  let checkedAt = Number.NEGATIVE_INFINITY;
  /** The last state of the measurements that was tried, taken or not. */
  let tried = kernels.revision;
  let trial: { cases: AsyncGenerator<Case[], void, void>; next?: Kernels; misses: Miss[]; nextMisses: Miss[] } | undefined;

  const gpus = async () => (await cards.get()).map((c) => c.gpu);
  const begin = async (next?: Kernels) => ({
    cases: measuredCases({
      get,
      gpus: await gpus(),
      hubFor: async (repo) => {
        for (const s of sources) {
          const id = await s.locate(repo).catch(() => undefined);
          if (id !== undefined) return { hub: hubOf(s, files(s)), repo: id };
        }
        return undefined;
      },
    }),
    ...(next ? { next } : {}),
    misses: [],
    nextMisses: [],
  });

  return {
    cards,
    suggestions: refreshed(async () => suggest(sources, (await recipes.get())?.ids, now()), (value) => (value.partly.length ? HOUR : 6 * HOUR), now),
    engine: refreshed(
      () => readEngine(get).catch(() => undefined),
      (value) => (value?.kinds === undefined ? HOUR : DAY),
      now,
    ),
    async recipe(names) {
      const all = await recipes.get();
      return all && readRecipe(get, all, names);
    },
    kernels: () => kernels,
    accuracy: () => accuracy,
    async upkeep() {
      if (now() - askedAt >= DAY) {
        askedAt = now();
        const revision = await currentRevision(get);
        if (revision !== tried) {
          const read = await readKernels(get, await gpus(), await readRelease(get, revision));
          // A card that is no longer measured keeps what is known of it.
          trial = await begin({ ...read, cards: [...read.cards, ...kernels.cards.filter((c) => !read.cards.some((r) => r.system === c.system))] });
        }
        return true;
      }
      if (!trial && now() - checkedAt < DAY) return false;
      trial ??= await begin();
      const step = await trial.cases.next();
      if (!step.done) {
        trial.misses.push(...missesOf(step.value, kernels.cards));
        if (trial.next) trial.nextMisses.push(...missesOf(step.value, trial.next.cards));
        return true;
      }
      let { misses } = trial;
      const typical = (m: readonly Miss[]) => quantile(m.map(off), 0.5);
      if (trial.next && trial.nextMisses.length > 0) {
        tried = trial.next.revision;
        if (typical(trial.nextMisses) <= NO_WORSE * typical(misses)) {
          kernels = trial.next;
          misses = trial.nextMisses;
        }
      }
      const read = bySite(misses, new Date(now()).toISOString().slice(0, 10));
      // A site that did not answer keeps its last result, with its date.
      accuracy = [...read, ...accuracy.filter((a) => !read.some((r) => r.site === a.site))];
      trial = undefined;
      checkedAt = now();
      return true;
    },
  };
}
