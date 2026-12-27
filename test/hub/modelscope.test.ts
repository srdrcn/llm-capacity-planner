import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { HubClient } from '../../src/hub/client';
import { MODELSCOPE, modelscopeHub, nameOf } from '../../src/hub/modelscope';
import { safetensorsStart } from '../cli/fixtures';

interface Seen {
  path: string;
  headers: Record<string, string>;
}

/** ModelScope with one model of its own, one under another account, and a weight file of `size` header bytes. */
function site(over: Record<string, () => Response> = {}, bytes: Uint8Array = safetensorsStart({ w: { dtype: 'BF16', shape: [2], data_offsets: [0, 4] } })) {
  const seen: Seen[] = [];
  const json = (v: unknown) => new Response(JSON.stringify(v));
  const inner = (async (input: Parameters<typeof fetch>[0], init?: RequestInit) => {
    const url = new URL(String(input));
    expect(url.origin).toBe(MODELSCOPE);
    const path = url.pathname + url.search;
    seen.push({ path, headers: Object.fromEntries(new Headers(init?.headers)) });
    const own = Object.entries(over).find(([p]) => path.startsWith(p));
    if (own) return own[1]();
    if (path === '/api/v1/models/org/m') return json({ Data: { StorageSize: 10, Libraries: ['transformers'], License: 'Apache License 2.0' } });
    if (path === '/api/v1/models/org/announced') return json({ Data: { StorageSize: 0 } });
    if (path === '/api/v1/models/mirror/big-model') return json({ Data: { StorageSize: 10 } });
    if (path.startsWith('/api/v1/models/org/m/repo/files')) return json({ Data: { Files: [{ Path: 'a dir', Size: 0, Type: 'tree' }, { Path: 'model.safetensors', Size: 4096, Sha256: 'abc', Type: 'blob' }] } });
    if (path.startsWith('/openapi/v1/models')) {
      const models = [{ id: 'fork/Big-Model-GGUF' }, { id: 'mirror/big-model', downloads: 9, likes: 2, license: 'mit', params: 5, created_at: '2026-01-01', tags: ['library:safetensors'] }, { id: 'other/big-model' }];
      return json({ data: { models } });
    }
    if (path.startsWith('/models/')) {
      const m = /bytes=(\d+)-(\d+)/.exec(new Headers(init?.headers).get('range') ?? '');
      return m ? new Response(bytes.slice(Number(m[1]), Number(m[2]) + 1), { status: 206 }) : json({ whole: true });
    }
    return new Response('', { status: 404 });
  }) as typeof fetch;
  return { hub: modelscopeHub(inner), seen };
}

beforeEach(() => void vi.useFakeTimers({ toFake: ['setTimeout'] }));
afterEach(() => void vi.useRealTimers());

describe('locate', () => {
  it('finds a model under its own name, or the most downloaded of the same name', async () => {
    const { hub, seen } = site();
    expect(await hub.locate('org/m')).toBe('org/m');
    expect(await hub.locate('lab/Big-Model')).toBe('mirror/big-model');
    // Asked once.
    const before = seen.length;
    await hub.locate('org/m');
    expect(seen).toHaveLength(before);
    expect(nameOf('Org/Big-Model')).toBe('big-model');
  });

  it('a page without files is not a model, and nothing missing is remembered', async () => {
    const { hub, seen } = site();
    expect(await hub.locate('org/announced')).toBeUndefined();
    const before = seen.length;
    expect(await hub.locate('org/announced')).toBeUndefined();
    expect(seen.length).toBeGreaterThan(before);
  });

  it('forgets a place after an hour and a failure at once', async () => {
    let down = true;
    const { hub, seen } = site({ '/api/v1/models/org/m': () => (down ? new Response('', { status: 502 }) : new Response(JSON.stringify({ Data: { StorageSize: 1 } }))) });
    await expect(hub.locate('org/m')).rejects.toThrow('HTTP 502');
    down = false;
    expect(await hub.locate('org/m')).toBe('org/m');
    const before = seen.length;
    vi.advanceTimersByTime(60 * 60 * 1000);
    await hub.locate('org/m');
    expect(seen).toHaveLength(before + 1);
  });
});

describe('list', () => {
  it('passes the question on and fills what the site leaves out', async () => {
    const { hub, seen } = site();
    const found = await hub.list({ search: 'big', task: 'text-generation', sort: 'default', limit: 5, page: 2 });
    expect(seen[0]!.path).toBe('/openapi/v1/models?page_size=5&sort=default&page_number=2&search=big&filter.task=text-generation');
    expect(found[0]).toEqual({ id: 'fork/Big-Model-GGUF', downloads: 0, likes: 0, license: '', params: 0, createdAt: '', tags: [] });
    expect(found[1]).toMatchObject({ downloads: 9, params: 5, createdAt: '2026-01-01' });
    expect(await site({ '/openapi': () => new Response('{}') }).hub.list({})).toEqual([]);
  });
});

describe('as a hub', () => {
  const client = (h: { fetch: typeof fetch }) => new HubClient({ fetch: h.fetch, baseUrl: MODELSCOPE, getToken: () => 'hf_secret' });

  it('answers what HubClient asks, and never passes a token on', async () => {
    const { hub, seen } = site();
    const c = client(hub);
    expect(await c.info('org/m')).toMatchObject({ tags: ['transformers', 'safetensors'] });
    expect(await c.files('org/m')).toMatchObject([{ path: 'model.safetensors', sizeBytes: 4096 }]);
    expect(await c.json('org/m', 'config.json', 'main')).toEqual({ whole: true });
    expect((await c.safetensorsHeader('org/m', 'model.safetensors', 'main')).header).toMatchObject({ w: { dtype: 'BF16' } });
    expect(seen.map((s) => s.path)).toContain('/models/org/m/resolve/master/config.json');
    // The header came with the first request of the file.
    expect(seen.filter((s) => s.path.endsWith('model.safetensors'))).toHaveLength(1);
    for (const s of seen) expect(s.headers).not.toHaveProperty('authorization');
    expect(JSON.stringify(seen)).not.toContain('hf_secret');
  });

  it('reads the model of another account under the name asked', async () => {
    const { hub, seen } = site();
    expect(await client(hub).info('lab/Big-Model')).toMatchObject({ tags: ['safetensors'] });
    await client(hub).json('lab/Big-Model', 'config.json', 'v1');
    expect(seen.at(-1)!.path).toBe('/models/mirror/big-model/resolve/v1/config.json');
    // The page may vanish between the listing and the reading.
    const gone = site({ '/api/v1/models/mirror/big-model': () => new Response('', { status: 404 }) });
    expect(await client(gone.hub).info('lab/Big-Model')).toMatchObject({ tags: ['safetensors'] });
  });

  it('reads a header longer than the first request in a second one', async () => {
    const long = safetensorsStart({ __metadata__: { pad: 'x'.repeat(200_000) }, w: { dtype: 'BF16', shape: [2], data_offsets: [0, 4] } });
    const { hub, seen } = site({}, long);
    expect((await client(hub).safetensorsHeader('org/m', 'model.safetensors', 'main')).header).toHaveProperty('w');
    expect(seen.filter((s) => s.path.endsWith('model.safetensors')).map((s) => s.headers.range)).toEqual(['bytes=0-131071', expect.stringMatching(/^bytes=8-/)]);
  });

  it('answers 404 for a repo or an address it does not know, and the status of a site that refuses', async () => {
    const { hub } = site({ '/openapi': () => new Response('{"data":{"models":[]}}') });
    expect((await hub.fetch(`${MODELSCOPE}/api/models/no/body`)).status).toBe(404);
    expect((await hub.fetch(`${MODELSCOPE}/elsewhere`)).status).toBe(404);
    const refused = site({ '/api/v1/models/org/m': () => new Response('', { status: 429 }) });
    expect((await refused.hub.fetch(`${MODELSCOPE}/api/models/org/m`)).status).toBe(429);
    const noRange = site({ '/models/': () => new Response('', { status: 403 }) });
    expect((await noRange.hub.fetch(`${MODELSCOPE}/org/m/resolve/main/model.safetensors`, { headers: { range: 'bytes=0-7' } })).status).toBe(403);
    const noFiles = site({ '/api/v1/models/org/m/repo': () => new Response('', { status: 404 }) });
    expect(await (await noFiles.hub.fetch(`${MODELSCOPE}/api/models/org/m/tree/main`)).json()).toEqual([]);
    const cut = modelscopeHub(() => Promise.reject(new Error('no route')));
    await expect(cut.fetch(`${MODELSCOPE}/api/models/org/m`)).rejects.toThrow('no route');
  });

  it('searches safetensors models only', async () => {
    const { hub, seen } = site();
    expect(await (await hub.fetch(`${MODELSCOPE}/api/models?search=big&limit=3`)).json()).toEqual([{ id: 'mirror/big-model', tags: ['safetensors'], safetensors: { total: 5 } }]);
    await hub.fetch(`${MODELSCOPE}/api/models`);
    expect(seen.map((s) => s.path)).toEqual(['/openapi/v1/models?page_size=3&sort=downloads&search=big', '/openapi/v1/models?page_size=20&sort=downloads']);
  });
});
