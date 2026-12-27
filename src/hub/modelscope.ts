/**
 * ModelScope (modelscope.cn) as a model hub: the open checkpoints most labs also publish there, read without an
 * account or a token. `modelscopeHub` answers the few hub endpoints HubClient asks for (info, tree, files with Range,
 * search) in the same shapes as Hugging Face, so the planner reads a model from either without knowing which.
 *
 * A lab's account may have another name there ("openai/gpt-oss-120b" is "openai-mirror/gpt-oss-120b"): a repo that
 * does not exist under the asked name is looked up by its model name, and the most downloaded one of that exact name
 * is read. `locate` tells which, so the answer can show it.
 */

export const MODELSCOPE = 'https://www.modelscope.cn';

/** Bytes read with a safetensors file's first request: most headers are whole in it, and need no second one. */
const HEAD_BYTES = 128 * 1024;

/** How long a repo's place is remembered. */
const REMEMBERED_MS = 60 * 60 * 1000;

/** One model of a ModelScope listing. */
export interface ListedModel {
  id: string;
  downloads: number;
  likes: number;
  license: string;
  /** Parameters as the site counts them (stored elements: a packed 4-bit checkpoint counts fewer). */
  params: number;
  createdAt: string;
  tags: string[];
}

export interface ModelscopeHub {
  fetch: typeof fetch;
  /** The repo a name is read from (itself, or the same model under another account); undefined when there is none. */
  locate(repo: string): Promise<string | undefined>;
  /** Models matching words, most downloaded first; without words, the most downloaded of a task (at most 50 a page). */
  list(q: { search?: string; task?: string; sort?: 'downloads' | 'default' | 'likes'; limit?: number; page?: number }): Promise<ListedModel[]>;
}

const json = (v: unknown) => new Response(JSON.stringify(v), { status: 200, headers: { 'content-type': 'application/json' } });
const missing = () => new Response(null, { status: 404, headers: { 'x-error-code': 'RepoNotFound' } });

/** A model name without its account, in lower case. */
export const nameOf = (repo: string) => repo.slice(repo.lastIndexOf('/') + 1).toLowerCase();

/** What a repo's page says of it. */
interface Info {
  StorageSize?: number;
  Libraries?: string[];
  License?: string;
}

/** An answer of the site that is not the JSON expected: the site is there, but not serving. */
class SiteError extends Error {
  constructor(readonly status: number) {
    super(`ModelScope returned HTTP ${status}`);
  }
}

interface RawListed {
  id: string;
  downloads?: number;
  likes?: number;
  license?: string;
  params?: number;
  created_at?: string;
  tags?: string[];
}

export function modelscopeHub(inner: typeof fetch, base = MODELSCOPE): ModelscopeHub {
  const origin = new URL(base).origin;
  const located = new Map<string, Promise<{ id: string; info?: Info } | undefined>>();
  const heads = new Map<string, Uint8Array>();

  /** GET as JSON; undefined on 404. No header of the caller is passed on (a Hugging Face token never leaves). */
  const get = async (path: string): Promise<Record<string, unknown> | undefined> => {
    const res = await inner(`${origin}${path}`);
    if (res.status === 404) return undefined;
    if (!res.ok) throw new SiteError(res.status);
    return (await res.json()) as Record<string, unknown>;
  };

  const info = async (repo: string) => {
    const data = (await get(`/api/v1/models/${repo}`))?.Data as Info | null | undefined;
    // An entry without files is a page announced, not a model.
    return data?.StorageSize ? data : undefined;
  };

  const list: ModelscopeHub['list'] = async (q) => {
    const p = new URLSearchParams({ page_size: String(q.limit ?? 20), sort: q.sort ?? 'downloads' });
    if (q.page) p.set('page_number', String(q.page));
    if (q.search) p.set('search', q.search);
    if (q.task) p.set('filter.task', q.task);
    const raw = (await get(`/openapi/v1/models?${p.toString()}`))?.data as { models?: RawListed[] } | undefined;
    return (raw?.models ?? []).map((m) => ({
      id: m.id,
      downloads: m.downloads ?? 0,
      likes: m.likes ?? 0,
      license: m.license ?? '',
      params: m.params ?? 0,
      createdAt: m.created_at ?? '',
      tags: m.tags ?? [],
    }));
  };

  const find = (repo: string): Promise<{ id: string; info?: Info } | undefined> => {
    const hit = located.get(repo);
    if (hit) return hit;
    const found = (async () => {
      const own = await info(repo);
      if (own) return { id: repo, info: own };
      const same = (await list({ search: nameOf(repo) })).filter((m) => m.id !== repo && nameOf(m.id) === nameOf(repo));
      return same[0] && { id: same[0].id };
    })();
    located.set(repo, found);
    // Only a model found is remembered, for a while: one that is missing may be published, a failure may pass.
    found.then(
      (f) => f ?? located.delete(repo),
      () => located.delete(repo),
    );
    setTimeout(() => located.delete(repo), REMEMBERED_MS).unref();
    return found;
  };

  /** Bytes of a file: the first request of a safetensors file reads ahead, the header's own range is cut from it. */
  const range = async (url: string, wanted: string): Promise<Response> => {
    const m = /^bytes=(\d+)-(\d+)$/.exec(wanted);
    if (!m) return inner(url);
    const [from, to] = [Number(m[1]), Number(m[2])];
    const part = (bytes: Uint8Array) => new Response(bytes.slice(from, to + 1), { status: 206 });
    const kept = heads.get(url);
    heads.delete(url);
    if (kept && to < kept.length) return part(kept);
    if (from > 0) return inner(url, { headers: { range: wanted } });
    const res = await inner(url, { headers: { range: `bytes=0-${HEAD_BYTES - 1}` } });
    if (res.status !== 206) return res;
    const bytes = new Uint8Array(await res.arrayBuffer());
    heads.set(url, bytes);
    return part(bytes);
  };

  const answer = async (input: Parameters<typeof fetch>[0], init?: RequestInit): Promise<Response> => {
    const url = new URL(String(input));
    const path = decodeURIComponent(url.pathname);
    if (path === '/api/models') {
      const found = await list({ search: url.searchParams.get('search') ?? '', limit: Number(url.searchParams.get('limit') ?? 20) });
      return json(found.filter((m) => m.tags.includes('library:safetensors')).map((m) => ({ id: m.id, tags: ['safetensors'], safetensors: { total: m.params } })));
    }
    const api = /^\/api\/models\/([^/]+\/[^/]+)(\/tree\/.+|\/revision\/.+)?$/.exec(path);
    const file = /^\/([^/]+\/[^/]+)\/resolve\/([^/]+)\/(.+)$/.exec(path);
    const repo = (api ?? file)?.[1];
    const at = repo === undefined ? undefined : await find(repo);
    if (at === undefined) return missing();
    const real = at.id;
    if (file) {
      // The hub's "main" is "master" here.
      const revision = file[2] === 'main' ? 'master' : (file[2] as string);
      return range(`${origin}/models/${real}/resolve/${encodeURIComponent(revision)}/${(file[3] as string).split('/').map(encodeURIComponent).join('/')}`, new Headers(init?.headers).get('range') ?? '');
    }
    if (api?.[2]?.startsWith('/tree/')) {
      const files = (await get(`/api/v1/models/${real}/repo/files?Revision=master&Recursive=true`))?.Data as { Files: { Path: string; Size: number; Sha256?: string; Type: string }[] } | undefined;
      return json((files?.Files ?? []).filter((f) => f.Type === 'blob').map((f) => ({ type: 'file', path: f.Path, size: f.Size, lfs: { oid: f.Sha256, size: f.Size } })));
    }
    const d = at.info ?? (await info(real));
    return json({ id: real, tags: [...(d?.Libraries ?? []), 'safetensors'], gated: false, ...(d?.License ? { cardData: { license: d.License } } : {}) });
  };

  return {
    locate: async (repo) => (await find(repo))?.id,
    list,
    fetch: (async (input: Parameters<typeof fetch>[0], init?: RequestInit) => {
      try {
        return await answer(input, init);
      } catch (e) {
        if (e instanceof SiteError) return new Response(null, { status: e.status });
        throw e;
      }
    }) as typeof fetch,
  };
}
