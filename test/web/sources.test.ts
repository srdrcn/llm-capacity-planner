import { describe, expect, it } from 'vitest';
import { paramsOf, pick, search, suggest } from '../../src/web/discover';
import { firstAnswer, modelSources, type FoundModel, type ModelSource } from '../../src/web/sources';

const NOW = Date.parse('2026-12-01T00:00:00Z');
type Answer = (url: URL, headers: Headers) => Response;
const net = (answer: Answer, seen: { url: string; auth: string | null }[] = []): typeof fetch =>
  ((input: string, init?: RequestInit) => {
    const headers = new Headers(init?.headers);
    seen.push({ url: input, auth: headers.get('authorization') });
    return Promise.resolve(answer(new URL(input), headers));
  }) as unknown as typeof fetch;
const json = (v: unknown, status = 200) => new Response(JSON.stringify(v), { status });

describe('modelSources', () => {
  it('ModelScope first, then Hugging Face; MODEL_SOURCES changes it', () => {
    const ids = (env: Record<string, string>) => modelSources(fetch, env).map((s) => s.id);
    expect(ids({})).toEqual(['modelscope', 'huggingface']);
    expect(ids({ MODEL_SOURCES: ' HuggingFace , nowhere' })).toEqual(['huggingface']);
    expect(() => ids({ MODEL_SOURCES: 'nowhere' })).toThrow(/MODEL_SOURCES names no known site \(modelscope, huggingface\)/);
  });

  it('gives a Hugging Face token to Hugging Face only', async () => {
    const seen: { url: string; auth: string | null }[] = [];
    const get = net((u) => (u.hostname === 'www.modelscope.cn' ? json({ data: { models: [] } }) : json([])), seen);
    const [ms, hf] = modelSources(get, { HF_TOKEN: 'hf_x', HUGGING_FACE_HUB_TOKEN: 'hf_y', PATH: '/bin' }) as [ModelSource, ModelSource];
    expect(ms.env).toEqual({ HF_TOKEN: undefined, HUGGING_FACE_HUB_TOKEN: undefined, PATH: '/bin' });
    expect(hf.env.HF_TOKEN).toBe('hf_x');
    await Promise.all([ms.list({ search: 'q' }), hf.list({ search: 'q' })]);
    expect(seen.map((s) => [new URL(s.url).hostname, s.auth])).toEqual([
      ['www.modelscope.cn', null],
      ['huggingface.co', 'Bearer hf_x'],
    ]);
  });

  it('lists ModelScope models with downloads by month, without converted copies', async () => {
    const of = (id: string, over = {}) => ({ id, downloads: 1200, license: 'Apache License 2.0', params: 9e9, created_at: '2026-06-04T00:00:00Z', tags: ['library:safetensors'], ...over });
    const [ms] = modelSources(net(() => json({ data: { models: [of('a/M-9B'), of('a/M-GGUF'), of('a/x-lora'), of('a/pytorch', { tags: [] }), of('b/New', { params: 0, created_at: undefined, license: 'MIT' })] } })), {}, () => NOW) as [ModelSource];
    expect(await ms.list({})).toEqual([
      { id: 'a/M-9B', license: 'apache-2.0', paramsB: 9, createdAt: '2026-06-04T00:00:00Z', popularity: 200 },
      { id: 'b/New', license: 'mit', createdAt: '', popularity: 1200 },
    ]);
    expect(ms.page('a/M-9B')).toBe('https://www.modelscope.cn/models/a/M-9B');
    const [none] = modelSources(net(() => new Response('', { status: 404 })), {}) as [ModelSource];
    expect(await none.locate('a/b')).toBeUndefined();
  });

  it('lists and locates on Hugging Face, or the mirror named', async () => {
    const seen: { url: string; auth: string | null }[] = [];
    const get = net((u) => {
      if (u.pathname === '/api/models/a/b') return json({ id: 'A/B' });
      if (u.pathname === '/api/models/no/such') return new Response('', { status: 401 });
      if (u.pathname === '/api/models/x/y') return new Response('', { status: 404 });
      if (u.pathname !== '/api/models') return new Response('', { status: 429 });
      return json([{ id: 'a/M', downloads: 7, createdAt: 'd', safetensors: { total: 2e9 }, cardData: { license: 'apache-2.0' } }, { id: 'a/M-onnx' }, { id: 'a/bare' }]);
    }, seen);
    const [hf] = modelSources(get, { MODEL_SOURCES: 'huggingface', HF_ENDPOINT: 'https://mirror.test/hf/' }) as [ModelSource];
    expect(hf.page('a/b')).toBe('https://mirror.test/hf/a/b');
    const [plain] = modelSources(get, { MODEL_SOURCES: 'huggingface' }) as [ModelSource];
    expect(await plain.list({ task: 't', page: 2, limit: 50, sort: 'default' })).toEqual([
      { id: 'a/M', license: 'apache-2.0', paramsB: 2, createdAt: 'd', popularity: 7 },
      { id: 'a/bare', license: '', createdAt: '', popularity: 0 },
    ]);
    await plain.list({ page: 3 });
    const q = new URL(seen[0]!.url).searchParams;
    expect([q.get('sort'), q.get('skip'), q.get('pipeline_tag'), q.getAll('expand[]')]).toEqual(['trendingScore', '50', 't', ['downloads', 'createdAt', 'safetensors', 'cardData']]);
    expect(new URL(seen[1]!.url).searchParams.get('skip')).toBe('40');
    expect(await Promise.all([plain.locate('a/b'), plain.locate('no/such'), plain.locate('x/y')])).toEqual(['A/B', undefined, undefined]);
    await expect(plain.locate('busy/now')).rejects.toThrow('Hugging Face returned HTTP 429');
    const [empty] = modelSources(net(() => new Response('', { status: 404 })), { MODEL_SOURCES: 'huggingface' }) as [ModelSource];
    expect(await empty.list({})).toEqual([]);
  });
});

const fake = (name: string, list: ModelSource['list']): ModelSource => ({ id: 'modelscope', name, baseUrl: '', fetch, env: {}, locate: () => Promise.resolve(undefined), list, page: (r) => r });
const down = fake('down', () => Promise.reject(new Error('no route')));
const model = (id: string, over: Partial<FoundModel> = {}): FoundModel => ({ id, license: 'apache-2.0', createdAt: '2026-09-01', popularity: 10_000, ...over });

describe('firstAnswer', () => {
  it('the first usable one, nothing when none is, the failure when no site could be asked', async () => {
    const ask = (s: ModelSource) => s.list({});
    const good = fake('good', () => Promise.resolve([model('a/b')]));
    const empty = fake('empty', () => Promise.resolve([]));
    const some = (v: FoundModel[]) => v.length > 0;
    expect((await firstAnswer([down, empty, good], ask, some))?.source.name).toBe('good');
    expect(await firstAnswer([down, empty], ask, some)).toBeUndefined();
    await expect(firstAnswer([down], ask, some)).rejects.toThrow('no route');
  });
});

describe('suggestions', () => {
  it('reads the size a name declares, else the listing', () => {
    expect(paramsOf({ id: 'q/Qwen4-35B-A3B', paramsB: 5 })).toBe(35);
    expect(paramsOf({ id: 'd/Deep-1.6T' })).toBe(1600);
    expect(paramsOf({ id: 'g/gpt', paramsB: 21 })).toBe(21);
    expect(paramsOf({ id: 'g/gpt' })).toBeUndefined();
  });

  it('picks open, recent, popular models of each size, one per name', () => {
    const sizes = pick(
      [
        model('a/Chat-9B', { popularity: 6000 }),
        model('b/Chat-9B', { popularity: 9000 }),
        model('a/Chat-30B'),
        model('a/Chat-300B'),
        model('a/Chat-2B'),
        model('a/Chat-Unknown'),
        model('a/Closed-9B', { license: 'other' }),
        model('a/Chat-9B-FP8'),
        model('a/Chat-9B-bf16-top32'),
        model('a/Embedding-9B'),
        model('a/Rare-9B', { popularity: 10 }),
        model('a/Old-9B', { createdAt: '2024-01-01' }),
        model('a/Undated-9B', { createdAt: '' }),
      ],
      NOW,
    );
    expect(Object.values(sizes).map((s) => s.map((m) => [m.id, m.paramsB]))).toEqual([[['b/Chat-9B', 9]], [['a/Chat-30B', 30]], [['a/Chat-300B', 300]]]);
  });

  it('asks the next site when one has nothing, and says which answered', async () => {
    const good = fake('good', (q) => Promise.resolve(q.page === 2 ? [] : [model('a/Chat-9B')]));
    expect(await suggest([down, fake('empty', () => Promise.resolve([])), good], NOW)).toMatchObject({ source: 'good', readAt: '2026-12-01T00:00:00.000Z', sizes: { small: [{ id: 'a/Chat-9B' }], medium: [], large: [] } });
    await expect(suggest([fake('empty', () => Promise.resolve([]))])).rejects.toThrow(/no model listing/);
  });

  it('searches by words', async () => {
    const good = fake('good', (q) => Promise.resolve(q.search === 'chat' ? [model('a/Chat-9B'), model('a/Chat')] : []));
    expect(await search([down, good], 'chat')).toMatchObject({ source: 'good', models: [{ id: 'a/Chat-9B', paramsB: 9 }, { id: 'a/Chat' }] });
    expect(await search([good], 'nothing')).toEqual({ source: 'good', models: [] });
  });
});
