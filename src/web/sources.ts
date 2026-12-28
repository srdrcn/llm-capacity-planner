/**
 * Where models are read from: open hubs, tried in order, so that no single site is needed. A model is read whole from
 * the first one that has it; the next is asked when a site does not answer, refuses or does not have the model.
 *
 * MODEL_SOURCES sets the order ("modelscope,huggingface" by default; one name uses that site only).
 */
import { MODELSCOPE, modelscopeHub, nameOf, type ListedModel } from '../hub/modelscope';

export interface ModelQuery {
  search?: string;
  task?: string;
  sort?: 'downloads' | 'default';
  /** Models wanted, at most 200. */
  limit?: number;
}

/** A model of a listing, the same from every site. */
export interface FoundModel {
  id: string;
  license: string;
  /** Billions of parameters; undefined when the site does not say. */
  paramsB?: number;
  /** The sites that list it give sizes far apart: neither is to be shown. */
  unsure?: true;
  createdAt: string;
  /** Downloads per month. */
  popularity: number;
}

export interface ModelSource {
  id: 'modelscope' | 'huggingface';
  name: string;
  baseUrl: string;
  /** Answers the hub endpoints HubClient reads, at baseUrl. */
  fetch: typeof fetch;
  /** The environment for reading from this site: a Hugging Face token is only ever given to Hugging Face. */
  env: Record<string, string | undefined>;
  /** The repo a name is read from there; undefined when the site does not have the model. */
  locate(repo: string): Promise<string | undefined>;
  list(q: ModelQuery): Promise<FoundModel[]>;
  /** The model's page. */
  page(repo: string): string;
}

/** Repos whose files these engines do not load, or that are not a model of their own. */
const NOT_LOADABLE = /gguf|mlx|onnx|openvino|(^|[-_.])(lora|adapter|draft|eagle\d*|mtp|dflash\d*|speculator)([-_.]|$)/i;

/** Models of a page of ModelScope's. */
const PAGE = 50;
const MONTH_MS = 30 * 24 * 60 * 60 * 1000;

const license = (raw: string) => (/^apache/i.test(raw) ? 'apache-2.0' : /^mit\b/i.test(raw) ? 'mit' : raw.toLowerCase());

function modelscope(inner: typeof fetch, env: ModelSource['env'], now: () => number): ModelSource {
  const hub = modelscopeHub(inner);
  const found = (m: ListedModel): FoundModel => ({
    id: m.id,
    license: license(m.license),
    ...(m.params > 0 ? { paramsB: m.params / 1e9 } : {}),
    createdAt: m.createdAt,
    // The site counts downloads since the beginning.
    popularity: m.downloads / Math.max(1, (now() - Date.parse(m.createdAt)) / MONTH_MS || 1),
  });
  return {
    id: 'modelscope',
    name: 'ModelScope',
    baseUrl: MODELSCOPE,
    fetch: hub.fetch,
    env: { ...env, HF_TOKEN: undefined, HUGGING_FACE_HUB_TOKEN: undefined },
    locate: (repo) => hub.locate(repo),
    list: async ({ limit = 20, ...q }) => (await Promise.all(Array.from({ length: Math.ceil(limit / PAGE) }, (_, i) => hub.list({ ...q, limit: Math.min(limit, PAGE), page: i + 1 })))).flat().filter((m) => m.tags.includes('library:safetensors') && !NOT_LOADABLE.test(nameOf(m.id))).map(found),
    page: (repo) => `${MODELSCOPE}/models/${repo}`,
  };
}

interface HfListed {
  id: string;
  downloads?: number;
  createdAt?: string;
  safetensors?: { total?: number };
  cardData?: { license?: unknown };
}

function huggingface(inner: typeof fetch, env: ModelSource['env'], baseUrl: string): ModelSource {
  const token = env.HF_TOKEN;
  const headers: Record<string, string> = token ? { authorization: `Bearer ${token}` } : {};
  const read = async (path: string): Promise<unknown> => {
    const res = await inner(`${baseUrl}${path}`, { headers });
    // Without a token the site answers 401 for a repo that does not exist.
    if (res.status === 404 || res.status === 401) return undefined;
    if (!res.ok) throw new Error(`Hugging Face returned HTTP ${res.status}`);
    return res.json();
  };
  return {
    id: 'huggingface',
    name: 'Hugging Face',
    baseUrl,
    fetch: inner,
    env,
    locate: async (repo) => ((await read(`/api/models/${repo}`)) as { id?: string } | undefined)?.id,
    list: async (q) => {
      const p = new URLSearchParams({ filter: 'safetensors', sort: q.sort === 'default' ? 'trendingScore' : 'downloads', direction: '-1', limit: String(q.limit ?? 20) });
      if (q.search) p.set('search', q.search);
      if (q.task) p.set('pipeline_tag', q.task);
      for (const e of ['downloads', 'createdAt', 'safetensors', 'cardData']) p.append('expand[]', e);
      return (((await read(`/api/models?${p.toString()}`)) ?? []) as HfListed[])
        .filter((m) => !NOT_LOADABLE.test(nameOf(m.id)))
        .map((m) => ({
          id: m.id,
          license: license(typeof m.cardData?.license === 'string' ? m.cardData.license : ''),
          ...(m.safetensors?.total ? { paramsB: m.safetensors.total / 1e9 } : {}),
          createdAt: m.createdAt ?? '',
          popularity: m.downloads ?? 0,
        }));
    },
    page: (repo) => `${baseUrl}/${repo}`,
  };
}

/** The sites of MODEL_SOURCES, in its order. */
export function modelSources(inner: typeof fetch, env: Record<string, string | undefined>, now: () => number = Date.now): ModelSource[] {
  const make: Record<string, () => ModelSource> = {
    modelscope: () => modelscope(inner, env, now),
    huggingface: () => huggingface(inner, env, (env.HF_ENDPOINT || 'https://huggingface.co').replace(/\/+$/, '')),
  };
  const wanted = (env.MODEL_SOURCES || 'modelscope,huggingface').split(',').map((s) => s.trim().toLowerCase());
  const sources = wanted.flatMap((name) => make[name]?.() ?? []);
  if (sources.length === 0) throw new Error(`MODEL_SOURCES names no known site (${Object.keys(make).join(', ')})`);
  return sources;
}

/** The first site's answer that is one; throws the last failure when no site could be asked. */
export async function firstAnswer<T>(sources: readonly ModelSource[], ask: (s: ModelSource) => Promise<T>, usable: (value: T) => boolean): Promise<{ source: ModelSource; value: T } | undefined> {
  let failure: unknown;
  let answered = false;
  for (const source of sources) {
    try {
      const value = await ask(source);
      answered = true;
      if (usable(value)) return { source, value };
    } catch (e) {
      failure = e;
    }
  }
  if (!answered) throw failure;
  return undefined;
}
