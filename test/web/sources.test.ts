import { describe, expect, it } from 'vitest';
import { paramsOf, pick, search, suggest } from '../../src/web/discover';
import { firstAnswer, modelSources, type FoundModel, type ModelQuery, type ModelSource } from '../../src/web/sources';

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
    const [ms] = modelSources(net(() => json({ data: { models: [of('a/M-9B'), of('a/M-GGUF'), of('a/x-lora'), of('a/pytorch', { tags: [] }), of('b/New', { params: 0, created_at: undefined, license: 'MIT License' })] } })), {}, () => NOW) as [ModelSource];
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
    expect(await plain.list({ task: 't', limit: 50, sort: 'default' })).toEqual([
      { id: 'a/M', license: 'apache-2.0', paramsB: 2, createdAt: 'd', popularity: 7 },
      { id: 'a/bare', license: '', createdAt: '', popularity: 0 },
    ]);
    await plain.list({});
    const q = new URL(seen[0]!.url).searchParams;
    expect([q.get('sort'), q.get('limit'), q.get('pipeline_tag'), q.getAll('expand[]')]).toEqual(['trendingScore', '50', 't', ['downloads', 'createdAt', 'safetensors', 'cardData']]);
    expect(new URL(seen[1]!.url).searchParams.get('limit')).toBe('20');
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

  const none = { old: [], other: [], copy: [], small: [], untried: [], replaced: [] };
  /** What is proposed, the newest first, and what is not, when the team has tried `tried` (all of them, when left out). */
  const sorted = (models: FoundModel[], tried = models.map((m) => m.id)) => {
    const { newest, leftOut } = pick([models], tried, NOW);
    return { newest: newest.map((m) => m.id), ...none, ...Object.fromEntries(Object.entries(leftOut).map(([rule, { count, most }]) => [rule, count === most.length ? most : count])) };
  };

  it('lists models twice: the most downloaded first, and the newest first', () => {
    const models = [model('a/Old-30B', { popularity: 90_000 }), model('a/New-300B', { createdAt: '2026-11-01', popularity: 20_000 }), model('b/Middle', { createdAt: '2026-10-01', paramsB: 12, popularity: 50_000 })];
    const lists = pick([models], ['a/Old-30B', 'a/New-300B', 'b/Middle'], NOW);
    expect(lists.downloaded.map((m) => [m.id, m.paramsB])).toEqual([['a/Old-30B', 30], ['b/Middle', 12], ['a/New-300B', 300]]);
    expect(lists.newest.map((m) => m.id)).toEqual(['a/New-300B', 'b/Middle', 'a/Old-30B']);
    // Twelve of each at most.
    const many = Array.from({ length: 14 }, (_, n) => model(`lab${n}/Chat${'abcdefghijklmn'[n]}-9B`));
    const most = pick([many], many.map((m) => m.id), NOW);
    expect([most.downloaded.length, most.newest.length]).toEqual([12, 12]);
  });

  it('names what it leaves out, by the rule', () => {
    const names = { old: ['a/Undated-9B', 'a/Aged-9B'], small: ['a/Tiny-2B'], other: ['a/Embedding-9B', 'a/Chat-9B-Base', 'a/Free-9B-Uncensored', 'a/Free-9B-OBLITERATED', 'a/Unknown'] };
    const models = [model('a/Aged-9B', { createdAt: '2024-01-01' }), model('a/Undated-9B', { createdAt: '' }), model('a/Tiny-2B'), ...names.other.map((id) => model(id))];
    expect(sorted(models)).toEqual({ newest: [], ...none, ...names });
    // The eight most downloaded, and how many there are.
    const tiny = pick([Array.from({ length: 9 }, (_, n) => model(`a/Tiny${'abcdefghi'[n]}-2B`, { popularity: n }))], [], NOW).leftOut.small;
    expect([tiny.count, tiny.most.length, tiny.most[0]]).toEqual([9, 8, 'a/Tinyi-2B']);
  });

  it('proposes what the team has tried, and what very many take of the makers on its list', () => {
    const models = [model('a/Tried-9B', { popularity: 5, license: 'other' }), model('a/Liked-30B', { popularity: 100_000 }), model('a/Rare-70B', { popularity: 99_999 }), model('x/Loud-9B', { popularity: 2_000_000 })];
    expect(sorted(models, ['A/tried-9B-FP8'])).toMatchObject({ newest: ['a/Liked-30B', 'a/Tried-9B'], untried: ['x/Loud-9B', 'a/Rare-70B'] });
    // Without its list the downloads alone speak for a model.
    expect(pick([models], undefined, NOW).downloaded.map((m) => m.id)).toEqual(['x/Loud-9B', 'a/Liked-30B']);
  });

  it('a model is listed once: in its newest version', () => {
    const versions = [
      model('q/Qwen3.5-35B-A3B', { createdAt: '2026-02-24', popularity: 300_000 }),
      model('q/Qwen4-35B-A3B', { createdAt: '2026-11-03' }),
      model('z/GLM-5', { createdAt: '2026-02-10', paramsB: 750 }),
      model('z/GLM-5.4', { createdAt: '2026-11-22', paramsB: 750 }),
      model('d/Deep-V4.1-Flash', { createdAt: '2026-09-10', paramsB: 550 }),
      model('d/Deep-V4.1-Flash-1017', { createdAt: '2026-10-17', paramsB: 550 }),
      model('g/gemma-4-31B', { createdAt: '2026-04-03' }),
      model('g/gemma-4-31B-it', { createdAt: '2026-04-03', popularity: 40_000 }),
      model('g/gemma-4-26B-A4B-it', { createdAt: '2026-04-03', popularity: 40_000 }),
      // The one that does not talk published later.
      model('g/gemma-4-26B-A4B', { createdAt: '2026-04-04' }),
    ];
    expect(sorted(versions)).toEqual({
      ...none,
      newest: ['z/GLM-5.4', 'q/Qwen4-35B-A3B', 'd/Deep-V4.1-Flash-1017', 'g/gemma-4-26B-A4B-it', 'g/gemma-4-31B-it'],
      replaced: ['q/Qwen3.5-35B-A3B', 'd/Deep-V4.1-Flash', 'z/GLM-5'],
      other: ['g/gemma-4-31B', 'g/gemma-4-26B-A4B'],
    });
    // Another size or kind is another model.
    expect(sorted([model('z/GLM-5.3-30B'), model('z/GLM-5.4-9B'), model('z/GLM-5.3-Flash-30B')]).replaced).toEqual([]);
  });

  it('files in several formats count as one model, and the plain ones stand for it', () => {
    const [m, ...more] = pick([[model('z/GLM-5.4-FP8', { paramsB: 750, popularity: 31_000 }), model('z/GLM-5.4', { paramsB: 750, popularity: 3900 }), model('z/GLM-5.4', { paramsB: 750, popularity: 3900 })]], ['z/GLM-5.4'], NOW).downloaded;
    expect([m!.id, m!.popularity, more]).toEqual(['z/GLM-5.4', 34_900, []]);
    // Some are only given packed.
    expect(sorted([model('t/Hy4-FP8', { paramsB: 774 })]).newest).toEqual(['t/Hy4-FP8']);
  });

  it('leaves out what others made of a model, and keeps the maker’s own later versions', () => {
    const all = [
      model('q/Qwen4-35B-A3B', { createdAt: '2026-11-03' }),
      model('x/Qwen4-35B-A3B-w4a8', { createdAt: '2026-11-04', popularity: 65_000 }),
      model('x/Swift-Qwen4-35B-A3B', { createdAt: '2026-11-07', popularity: 65_000 }),
      model('x/Qwen4-35B-A3B-Strata', { createdAt: '2026-11-08', popularity: 64_000 }),
      // The same name twice: the one most people take.
      model('mirror/gpt-120b', { popularity: 11_000 }),
      model('o/gpt-120b', { popularity: 12_000 }),
      // Names that only look alike.
      model('y/BigQwen4-35B-A3Bis', { createdAt: '2026-11-05', paramsB: 35 }),
      model('d/Deep-V4-30B', { createdAt: '2026-09-02' }),
      model('x/Deep-V4-30B-ascend', { createdAt: '2026-10-11' }),
      model('d/Deep-V4-30B-ascend-1214', { createdAt: '2026-10-12' }),
    ];
    const { newest, copy } = sorted(all, ['q/Qwen4-35B-A3B', 'o/gpt-120b', 'y/BigQwen4-35B-A3Bis', 'd/Deep-V4-30B', 'd/Deep-V4-30B-ascend-1214']);
    expect(newest.sort()).toEqual(['d/Deep-V4-30B', 'd/Deep-V4-30B-ascend-1214', 'o/gpt-120b', 'q/Qwen4-35B-A3B', 'y/BigQwen4-35B-A3Bis']);
    expect(copy).toEqual(['x/Swift-Qwen4-35B-A3B', 'x/Qwen4-35B-A3B-Strata', 'x/Deep-V4-30B-ascend']);
  });

  it('puts the sites together: the downloads of both, the earlier day, the name the team uses, no size they do not agree on', () => {
    const one = [model('ZhipuAI/GLM-5.4', { paramsB: 750, popularity: 500, license: '', createdAt: '2026-11-22' }), model('d/Deep-V4.1', { paramsB: 550, popularity: 400 }), model('copies/gemma-4-31B-it', { popularity: 900, paramsB: 20 }), model('o/Only', { paramsB: 9, popularity: 3 })];
    const two = [model('zai-org/GLM-5.4', { paramsB: 754, popularity: 100, license: 'mit', createdAt: '2026-11-01' }), model('d/Deep-V4.1', { paramsB: 760, popularity: 600 }), model('google/gemma-4-31B-it', { popularity: 800, paramsB: 31 }), model('o/Unsized-9B', { popularity: 2 })];
    const both = pick([one, two], ['zai-org/GLM-5.4-FP8', 'zai-org/GLM-5.4', 'd/Deep-V4.1', 'Google/gemma-4-31B-it', 'o/Only', 'o/Unsized-9B'], NOW).downloaded;
    expect(both).toEqual([
      { id: 'Google/gemma-4-31B-it', license: 'apache-2.0', paramsB: 31, createdAt: '2026-09-01', popularity: 1700 },
      { id: 'd/Deep-V4.1', license: 'apache-2.0', paramsB: 760, unsure: true, createdAt: '2026-09-01', popularity: 1000 },
      { id: 'zai-org/GLM-5.4', license: 'mit', paramsB: 750, createdAt: '2026-11-01', popularity: 600 },
      { id: 'o/Only', license: 'apache-2.0', paramsB: 9, createdAt: '2026-09-01', popularity: 3 },
      { id: 'o/Unsized-9B', license: 'apache-2.0', paramsB: 9, createdAt: '2026-09-01', popularity: 2 },
    ]);
  });

  it('asks every site, does without one that is down, and marks what cannot be read yet', async () => {
    const files = (status: number) => (() => (status ? Promise.resolve(new Response('{}', { status })) : Promise.reject(new Error('no route')))) as typeof fetch;
    const good = (name: string, status: number) => ({ ...fake(name, () => Promise.resolve([model('a/Chat-9B')])), fetch: files(status) });
    const tried = ['a/Chat-9B'];
    expect(await suggest([{ ...down, fetch: files(0) }, fake('empty', () => Promise.resolve([])), good('good', 200)], tried, NOW)).toMatchObject({ sources: ['good'], partly: ['down'], tried: true, readAt: '2026-12-01T00:00:00.000Z', downloaded: [{ id: 'a/Chat-9B' }], newest: [{ id: 'a/Chat-9B' }] });
    const marks = async (...status: number[]) => (await suggest(status.map((s, n) => good(`site ${n}`, s)), tried, NOW)).newest[0]!.unreadable;
    expect(await Promise.all([marks(404, 404), marks(404, 200), marks(404, 0), marks(404, 403)])).toEqual([true, undefined, undefined, undefined]);
    await expect(suggest([down])).rejects.toThrow('no route');
    // A listing that does not come is asked for once more, and it is told when it stays away.
    const shaky = (times: number) => ({ ...good('shaky', 200), list: (q: ModelQuery) => (q.sort === 'default' && times-- > 0 ? Promise.reject(new Error('busy')) : Promise.resolve([model(q.sort === 'default' ? 'a/New-9B' : 'a/Chat-9B')])) });
    const both = ['a/Chat-9B', 'a/New-9B'];
    const read = async (times: number) => {
      const { partly, newest } = await suggest([shaky(times)], both, NOW);
      return [partly, newest.map((m) => m.id).sort()];
    };
    expect(await read(0)).toEqual([[], both]);
    expect(await read(2)).toEqual([[], both]);
    expect(await read(4)).toEqual([['shaky'], ['a/Chat-9B']]);
    await expect(suggest([fake('empty', () => Promise.resolve([]))])).rejects.toThrow(/no model listing/);
  });

  it('searches by words', async () => {
    const good = fake('good', (q) => Promise.resolve(q.search === 'chat' ? [model('a/Chat-9B'), model('a/Chat')] : []));
    expect(await search([down, good], 'chat')).toMatchObject({ source: 'good', models: [{ id: 'a/Chat-9B', paramsB: 9 }, { id: 'a/Chat' }] });
    expect(await search([good], 'nothing')).toEqual({ source: 'good', models: [] });
  });
});
