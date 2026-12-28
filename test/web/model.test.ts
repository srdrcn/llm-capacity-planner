import { describe, expect, it } from 'vitest';
import type { Card } from '../../src/web/cards';
import type { Engine } from '../../src/web/live';
import { hubOf, modelAnswer, readModel, thinksBy, type CardAnswer, type ModelAnswer, type ModelDeps } from '../../src/web/model';
import type { Recipe, Word } from '../../src/web/recipe';
import type { ModelSource } from '../../src/web/sources';
import { configJson, qwenRepo, type FakeRepo } from '../cli/fixtures';
import { catalogBuiltin, HUB as CATALOG } from '../helpers/catalog';
import { cardNamed, CARDS, KERNELS, sourceOf } from '../helpers/live';

const Q = 'Qwen/Qwen3-8B';
const deps = (sources: ModelSource | ModelSource[], over: Partial<ModelDeps> = {}): ModelDeps => ({ sources: [sources].flat(), cards: CARDS, kernels: KERNELS, engine: undefined, files: (s) => s.fetch, ...over });
/** The models bundled with the command, as a source. */
const catalog = (): ModelSource => sourceOf({}, { name: 'Catalog', baseUrl: CATALOG, fetch: catalogBuiltin().fetch, locate: (repo) => Promise.resolve(repo.endsWith('-FP8') ? undefined : repo) });

async function answered(asked: string, d: ModelDeps): Promise<ModelAnswer> {
  const r = await modelAnswer(asked, d);
  if (!r.ok) throw new Error(`${r.problem}: ${r.detail}`);
  return r.answer;
}
const on = (a: ModelAnswer, card: string) => a.cards.find((c) => c.name === card) as CardAnswer;

describe('modelAnswer', () => {
  it('Qwen3-8B: what it is, where it was read, and every way to run it on every card', async () => {
    const engine: Engine = { version: '0.36.0', kinds: new Set(['Qwen3ForCausalLM']) };
    const a = await answered(Q, deps(sourceOf({ [Q]: qwenRepo() }), { engine }));
    expect(a.model).toEqual({
      id: Q,
      asked: Q,
      source: 'Hub',
      hub: 'huggingface',
      page: `https://hub.test/${Q}`,
      format: 'bf16',
      family: 'dense',
      paramsB: 8.1907,
      activeB: 7.5684,
      maxTokens: 40_960,
      vision: false,
      thinks: true,
      hostGB: 0,
      filesGB: 16.382,
      engine: 'vLLM',
      listed: { version: '0.36.0', known: true },
      compatChecked: false,
    });
    expect(a.kernels).toEqual({ version: KERNELS.version, published: KERNELS.published });
    expect(a.cards.map((c) => c.name)).toEqual(CARDS.map((c) => c.gpu.name));

    const h100 = on(a, 'H100');
    expect(h100).toMatchObject({ memoryGB: 80, segment: 'datacenter', soldIn: 1, perServer: 8, proposed: true, partial: false, notes: [], measured: { name: 'h100_sxm', own: true } });
    expect(h100).not.toHaveProperty('blocked');
    expect(h100).not.toHaveProperty('rent');
    expect(h100.ways.map((w) => w.tp)).toEqual([1, 2, 4, 8]);
    const [one, two] = h100.ways as [CardAnswer['ways'][number], CardAnswer['ways'][number]];
    // 8.19 billion values of two bytes, and what stays for 36 layers of 8 heads of 256 values.
    expect(one.weights).toBeCloseTo(16.38e9, -8);
    expect(one.room.groups).toEqual([{ window: null, perToken: Number((36 * 8 * 256 * 2).toPrecision(5)) }]);
    expect(one).toMatchObject({ cache: 'bf16', stepTokens: 8192, requests: 1024 });
    // The likely room, and the least there may be.
    expect(one.least).toBeLessThan(one.room.total);
    // The three together are the memory the engine sees.
    expect((one.room.total + one.weights + one.kept) / h100.memory).toBeCloseTo(1, 2);
    expect(two.weights).toBeCloseTo(one.weights / 2, -8);
    // Five digits of everything.
    for (const w of h100.ways) for (const n of [w.cost.fixed, w.cost.token, ...w.cost.write, w.least, w.weights]) expect(Number(n.toPrecision(5))).toBe(n);
  });

  it('a card nobody measured takes the times of its generation; one of an unknown generation has no way', async () => {
    const next: Card = { ...cardNamed('H100'), gpu: { ...cardNamed('H100').gpu, name: 'R200', id: 'r200', cc: 13 } };
    const a = await answered(Q, deps(sourceOf({ [Q]: qwenRepo() }), { cards: [cardNamed('RTX 5090'), next] }));
    expect(on(a, 'RTX 5090').measured?.own).toBe(false);
    expect(on(a, 'RTX 5090').ways.length).toBeGreaterThan(0);
    // Four at most in one server.
    expect(Math.max(...on(a, 'RTX 5090').ways.map((w) => w.tp))).toBeLessThanOrEqual(4);
    expect(on(a, 'R200')).toMatchObject({ blocked: 'unmeasured', ways: [] });
    expect(on(a, 'R200')).not.toHaveProperty('measured');
  });

  it('as many cards in a server as were measured together, where the cards themselves leave it open', async () => {
    const h100 = cardNamed('H100');
    const alone = { ...h100, gpu: { ...h100.gpu, maxPerServer: 4 as const } };
    const perServer = async (kernels: ModelDeps['kernels']) => on(await answered(Q, deps(sourceOf({ [Q]: qwenRepo() }), { cards: [alone], kernels })), 'H100').perServer;
    expect(await perServer(KERNELS)).toBe(8);
    expect(await perServer({ ...KERNELS, cards: KERNELS.cards.map(({ perServer: _, ...c }) => c) })).toBe(4);
  });

  it('what it costs to rent goes along with a card', async () => {
    const rent = { low: 2, usual: 3.7, clouds: 51 };
    const a = await answered(Q, deps(sourceOf({ [Q]: qwenRepo() }), { cards: [{ ...cardNamed('H100'), rent }] }));
    expect(on(a, 'H100').rent).toEqual(rent);
  });

  it('gpt-oss-120b: conversations in half the memory only where the engine was seen to do it', async () => {
    const a = await answered('openai/gpt-oss-120b', deps(catalog()));
    expect(a.model).toMatchObject({ format: 'mxfp4', family: 'moe', compatChecked: true });
    expect(a.model.activeB).toBeLessThan(a.model.paramsB / 10);
    const small = a.cards.filter((c) => c.ways.some((w) => w.cache === 'fp8')).map((c) => c.name);
    expect(small).toContain('B200');
    const { ways } = on(a, 'B200');
    const [whole, half] = ['bf16', 'fp8'].map((s) => ways.find((w) => w.tp === 1 && w.cache === s)) as [CardAnswer['ways'][number], CardAnswer['ways'][number]];
    const perToken = (w: typeof whole) => w.room.groups.reduce((x, g) => x + g.perToken, 0);
    expect(perToken(half)).toBe(perToken(whole) / 2);
  });

  it('a model too large for a card says so; so does an engine that does not start there', async () => {
    const glm = await answered('zai-org/GLM-5.3', deps(catalog(), { cards: [cardNamed('H100'), cardNamed('B300')] }));
    expect(on(glm, 'H100')).toMatchObject({ ways: [], blocked: 'memory' });
    expect(on(glm, 'B300').ways.length).toBeGreaterThan(0);
    const flash = await answered('deepseek-ai/DeepSeek-V4.1-Flash', deps(catalog(), { cards: [cardNamed('L40S'), cardNamed('B200')] }));
    expect(on(flash, 'L40S')).toMatchObject({ ways: [], blocked: 'engine', partial: true });
    expect(on(flash, 'L40S').notes[0]).toMatch(/\w/);
    expect(on(flash, 'B200').ways.length).toBeGreaterThan(0);
    // Its word tables wait in the server's memory.
    expect(flash.model.hostGB).toBeGreaterThan(50);
  });
});

describe('what the engine’s team says of the model', () => {
  /** A recipe that says the same of every card but the L40S. */
  const recipe = (word: Partial<Word>, over: Partial<Recipe> = {}): ModelDeps['recipe'] => () => Promise.resolve({ id: 'lab/A', page: 'https://recipes.test/lab/A', exact: true, tried: ['H200'], checkpoints: [], on: (gpu) => ({ refused: false, env: [], args: [], ...(gpu.name === 'L40S' ? {} : word) }), ...over });
  const own = { name: 'B200', own: true };
  const cards = [cardNamed('L40S'), cardNamed('B200')];

  it('goes over the rules where they ran it: no doubts, their way of keeping conversations, their settings', async () => {
    const asked: (readonly string[])[] = [];
    const says = recipe({ tried: own, cache: { format: 'nvfp4', keys: 1, args: ['--kv-cache-dtype nvfp4'] }, env: ['A=1'], args: ['--b'] }, { updated: '2026-12-23', from: '0.36.0' });
    const a = await answered(Q, deps(sourceOf({ [Q]: qwenRepo(), [`${Q}-FP8`]: qwenRepo() }), { cards, recipe: (names) => (asked.push(names), says!(names)) }));
    expect(asked).toEqual([[`${Q}-FP8`, Q]]);
    expect(a.model.recipe).toEqual({ page: 'https://recipes.test/lab/A', tried: ['H200'], updated: '2026-12-23', from: '0.36.0' });
    expect(a.model).not.toHaveProperty('lighter');
    const b200 = on(a, 'B200');
    expect(b200).toMatchObject({ tried: own, partial: false, notes: [], start: { env: ['A=1'], args: ['--b'], cache: { format: 'nvfp4', keys: 1, args: ['--kv-cache-dtype nvfp4'] } } });
    const one = (cache: string) => b200.ways.find((w) => w.tp === 1 && w.cache === cache)!;
    expect(one('nvfp4').room.groups[0]!.perToken / one('bf16').room.groups[0]!.perToken).toBeCloseTo(0.5625 / 2, 4);
    // Its times are those of the usual cache.
    expect(one('nvfp4').cost).toEqual(one('bf16').cost);
    expect(on(a, 'L40S')).not.toHaveProperty('tried');
    expect(on(a, 'L40S')).not.toHaveProperty('start');
    expect(on(a, 'L40S').ways.some((w) => w.cache === 'nvfp4')).toBe(false);
  });

  it('DeepSeek V4.1 Flash on the L40S: the rules say no, whoever ran the very checkpoint there knows better', async () => {
    const blocked = async (word: Partial<Word>, over: Partial<Recipe> = {}) => {
      const r = recipe(word, over)!;
      const sister = { ...cardNamed('L40S'), gpu: { ...cardNamed('L40S').gpu, name: 'L40S too' } };
      return (await answered('deepseek-ai/DeepSeek-V4.1-Flash', deps(catalog(), { cards: [sister], recipe: r }))).cards[0];
    };
    expect(await blocked({})).toMatchObject({ blocked: 'engine' });
    expect(await blocked({ tried: own }, { exact: false })).toMatchObject({ blocked: 'engine', tried: own });
    const runs = await blocked({ tried: own });
    expect(runs).toMatchObject({ partial: false, notes: [] });
    expect(runs).not.toHaveProperty('blocked');
    expect(runs?.ways.length).toBeGreaterThan(0);
  });

  it('settings alone, where it keeps conversations as usual', async () => {
    const start = async (word: Partial<Word>) => on(await answered(Q, deps(sourceOf({ [Q]: qwenRepo() }), { cards, recipe: recipe(word) })), 'B200').start;
    expect(await start({ args: ['--b'] })).toEqual({ env: [], args: ['--b'] });
    expect(await start({ env: ['A=1'] })).toEqual({ env: ['A=1'], args: [] });
    expect(await start({})).toBeUndefined();
    // Of most models nothing is said.
    const { model } = await answered(Q, deps(sourceOf({ [Q]: qwenRepo() }), { cards, recipe: () => Promise.resolve(undefined) }));
    expect(model).not.toHaveProperty('recipe');
    expect(model).not.toHaveProperty('lighter');
  });

  it('a card they saw it fail on is left out', async () => {
    const a = await answered(Q, deps(sourceOf({ [Q]: qwenRepo() }), { cards, recipe: recipe({ refused: true }) }));
    expect(on(a, 'B200')).toMatchObject({ blocked: 'engine', ways: [] });
    expect(on(a, 'L40S').ways.length).toBeGreaterThan(0);
  });

  it('its checkpoints in fewer bits, one of each kind and two at most, where the site has them, by their own names', async () => {
    const checkpoints = [['lab/A-FP8', 'fp8'], ['lab/A-Q', 'int2'], ['x/A-NVFP4', 'nvfp4'], ['y/A-NVFP4', 'nvfp4'], ['gone/A-INT4', 'int4'], ['busy/A-INT8', 'int8'], ['z/A-MXFP4', 'mxfp4']].map(([id, format]) => ({ id, format })) as Recipe['checkpoints'];
    const source = sourceOf({ [Q]: qwenRepo() }, { locate: (repo) => (repo.startsWith('busy') ? Promise.reject(new Error('busy')) : Promise.resolve(repo.startsWith('gone') || repo === `${Q}-FP8` ? undefined : repo.replace('x/', 'mirror/'))) });
    const lighter = async (list: Recipe['checkpoints']) => (await answered(Q, deps(source, { cards, recipe: recipe({}, { checkpoints: list }) }))).model.lighter;
    expect(await lighter(checkpoints)).toEqual([{ id: 'lab/A-FP8', format: 'fp8' }, { id: 'x/A-NVFP4', format: 'nvfp4' }]);
    expect(await lighter(checkpoints.slice(2))).toEqual([{ id: 'x/A-NVFP4', format: 'nvfp4' }, { id: 'z/A-MXFP4', format: 'mxfp4' }]);
    expect(await lighter([{ id: 'lab/A-BF16', format: 'bf16' }])).toBeUndefined();
  });

  it('other files of the same model that they use on a card, if these are as large as the ones sized', async () => {
    const [same, less] = [{ id: 'lab/A-FP8', format: 'mxfp8' }, { id: 'lab/A-NVFP4', format: 'nvfp4' }];
    const id = `${Q}-FP8`;
    const fp8 = qwenRepo();
    fp8.headers = Object.fromEntries(Object.entries(fp8.headers ?? {}).map(([file, tensors]) => [file, Object.fromEntries(Object.entries(tensors).map(([name, t]) => [name, /proj\.weight$/.test(name) ? { ...t, dtype: 'F8_E4M3' } : t]))]));
    const source = (names: Record<string, string>) => sourceOf({ [id]: fp8 }, { locate: (repo) => Promise.resolve(repo === id ? id : names[repo]) });
    const start = async (word: Partial<Word>, names: Record<string, string>) => {
      const a = await answered(id, deps(source(names), { cards, recipe: recipe(word, { checkpoints: [same, less] }) }));
      expect(a.model.format).toBe('fp8');
      expect(on(a, 'L40S')).not.toHaveProperty('start');
      return on(a, 'B200').start;
    };
    expect(await start({ instead: same }, { 'lab/A-FP8': 'mirror/A-FP8' })).toEqual({ id: 'mirror/A-FP8', env: [], args: [] });
    expect(await start({ instead: same, args: ['--b'] }, {})).toEqual({ env: [], args: ['--b'] });
    // The ones sized already, or smaller ones: those are another choice.
    expect(await start({ instead: same }, { 'lab/A-FP8': id })).toBeUndefined();
    expect(await start({ instead: less }, { 'lab/A-NVFP4': 'lab/A-NVFP4' })).toBeUndefined();
  });

  it('that a helper may guess words ahead', async () => {
    const said = async (over: Partial<Recipe>) => (await answered(Q, deps(sourceOf({ [Q]: qwenRepo() }), { cards, recipe: recipe({}, over) }))).model.recipe;
    expect(await said({ drafts: true })).toHaveProperty('drafts', true);
    expect(await said({})).not.toHaveProperty('drafts');
  });
});

/** A small model of one weight file. */
const small = (over: Partial<FakeRepo> = {}): FakeRepo => ({
  files: [{ path: 'config.json', size: 1 }, { path: 'model.safetensors', size: 4e9 }],
  configs: { '': { architectures: ['Qwen3ForCausalLM'], hidden_size: 1024, num_hidden_layers: 2, num_attention_heads: 8, vocab_size: 1000, intermediate_size: 4096 } },
  headers: { 'model.safetensors': { 'model.layers.0.mlp.down_proj.weight': { dtype: 'BF16', shape: [1024, 4096] }, 'model.layers.1.mlp.down_proj.weight': { dtype: 'BF16', shape: [1024, 4096] } } },
  ...over,
});
const only = { cards: [cardNamed('H100')] };

describe('which repo a model is read from', () => {
  const idOf = async (asked: string, source: ModelSource) => (await answered(asked, deps(source, only))).model;

  it('its publisher’s own FP8 version when there is one, said as such', async () => {
    expect(await idOf('lab/A-9B', sourceOf({ 'lab/A-9B': small(), 'lab/A-9B-FP8': small() }))).toMatchObject({ id: 'lab/A-9B-FP8', asked: 'lab/A-9B' });
    expect(await idOf('lab/A-9B', sourceOf({ 'lab/A-9B': small() }))).toMatchObject({ id: 'lab/A-9B', asked: 'lab/A-9B' });
    // One that is stored in so few bits itself, unless its settings cannot be read.
    const packed = small({ configs: { '': { ...small().configs![''] as object, quantization_config: { quant_method: 'mxfp8' } } } });
    expect(await idOf('lab/A-9B', sourceOf({ 'lab/A-9B': packed, 'lab/A-9B-FP8': small() }))).toMatchObject({ id: 'lab/A-9B' });
    expect(await idOf('lab/A-9B', sourceOf({ 'lab/A-9B': { ...packed, configs: {} }, 'lab/A-9B-FP8': small() }))).toMatchObject({ id: 'lab/A-9B-FP8' });
    // Asked by a name that already says how it is stored.
    expect(await idOf('lab/A-9B-AWQ', sourceOf({ 'lab/A-9B-AWQ': small(), 'lab/A-9B-AWQ-FP8': small() }))).toMatchObject({ id: 'lab/A-9B-AWQ' });
  });

  it('a site that keeps it under another account: that account’s FP8 version, not somebody else’s', async () => {
    const repos = { 'mirror/a-9b': small(), 'mirror/a-9b-FP8': small(), 'other/A-9B-FP8': small() };
    const at = (names: Record<string, string>) => sourceOf(repos, { locate: (repo) => Promise.resolve(names[repo]) });
    expect(await idOf('lab/A-9B', at({ 'lab/A-9B': 'mirror/a-9b', 'mirror/a-9b-FP8': 'mirror/a-9b-FP8' }))).toMatchObject({ id: 'mirror/a-9b-FP8', asked: 'lab/A-9B' });
    expect(await idOf('lab/A-9B', at({ 'lab/A-9B': 'mirror/a-9b', 'mirror/a-9b-FP8': 'other/A-9B-FP8' }))).toMatchObject({ id: 'mirror/a-9b' });
  });

  it('a site that fails to say whether there is an FP8 version still gives the model', async () => {
    const source = sourceOf({ 'lab/A-9B': small() }, { locate: (repo) => (repo.endsWith('FP8') ? Promise.reject(new Error('busy')) : Promise.resolve(repo)) });
    expect((await idOf('lab/A-9B', source)).id).toBe('lab/A-9B');
  });

  it('the next site when one does not answer, does not have it or cannot give it', async () => {
    const good = sourceOf({ 'lab/A-9B': small() }, { name: 'Good' });
    const cut = sourceOf({}, { name: 'Cut', locate: () => Promise.reject(new Error('no route')) });
    const empty = sourceOf({}, { name: 'Empty' });
    const broken = sourceOf({ 'lab/A-9B': small({ files: [{ path: 'model.gguf', size: 1 }] }) }, { name: 'Broken' });
    expect((await answered('lab/A-9B', deps([cut, empty, broken, good], only))).model.source).toBe('Good');
  });
});

describe('what is wrong', () => {
  const problem = async (asked: string, ...sources: ModelSource[]) => {
    const r = await modelAnswer(asked, deps(sources, only));
    return r.ok ? 'ok' : [r.problem, r.detail];
  };
  const cut = sourceOf({}, { name: 'Cut', locate: () => Promise.reject(new Error('no route')) });

  it('a name that is none', async () => {
    for (const bad of ['', 'qwen', 'a/b/c', '../etc/passwd', 'a/..', `a/${'b'.repeat(300)}`]) expect((await problem(bad))[0], bad).toBe('bad-request');
  });

  it('a model nobody has, one behind a licence, one that is no model for this engine', async () => {
    expect(await problem('lab/None', sourceOf({}))).toEqual(['not-found', 'Hub: lab/None']);
    expect(await problem('lab/Shut', sourceOf({ 'lab/Shut': small({ status: 403 }) }))).toEqual(['gated', expect.stringContaining('lab/Shut')]);
    expect(await problem('lab/Files', sourceOf({ 'lab/Files': small({ files: [{ path: 'model.gguf', size: 1 }] }) }))).toEqual(['unreadable', 'Hub: lab/Files has no safetensors weights']);
    expect(await problem('lab/Busy', sourceOf({ 'lab/Busy': small({ status: 429 }) }))).toEqual(['unreachable', expect.stringContaining('Hub')]);
  });

  it('of several sites’ failures, the one that says most about the model', async () => {
    expect((await problem('lab/Shut', cut, sourceOf({ 'lab/Shut': small({ status: 403 }) }), sourceOf({})))[0]).toBe('gated');
    expect((await problem('lab/None', cut, sourceOf({})))[0]).toBe('unreachable');
  });

  it('a model whose settings do not say what a word passes through is not given a speed', async () => {
    const experts = { architectures: ['X'], hidden_size: 1024, num_hidden_layers: 2, num_attention_heads: 8, num_experts: 64 };
    expect(await problem('lab/Moe', sourceOf({ 'lab/Moe': small({ configs: { '': experts } }) }))).toEqual(['unsized', expect.stringContaining('lab/Moe')]);
    expect((await problem('lab/Odd', sourceOf({ 'lab/Odd': small({ headers: undefined }) })))[0]).toBe('unsized');
  });

  it('a failure that is no error of a site is said as unreadable', async () => {
    const odd = sourceOf({ 'lab/A': small() }, { fetch: () => Promise.reject(new TypeError('odd')) });
    expect((await problem('lab/A', odd))[0]).toMatch(/unreachable|unreadable/);
  });
});

describe('readModel', () => {
  const read = (repo: FakeRepo) => {
    const s = sourceOf({ 'lab/A': repo });
    return readModel(hubOf(s, s.fetch), 'lab/A');
  };
  const with_ = (...names: string[]) => [...small().files, ...names.map((path) => ({ path, size: 1 }))];

  it('the kind of model, and the template its conversations are written with, from either file', async () => {
    expect(await read(small())).toMatchObject({ kind: 'Qwen3ForCausalLM', fileBytes: 4e9 });
    expect(await read(small())).not.toHaveProperty('template');
    expect((await read(small({ files: with_('tokenizer_config.json'), json: { 'tokenizer_config.json': { chat_template: 'one' } } }))).template).toBe('one');
    expect((await read(small({ files: with_('chat_template.jinja'), json: { 'chat_template.jinja': 'two' } }))).template).toContain('two');
  });

  it('goes without a template that cannot be read, and without a kind that is not named', async () => {
    const s = sourceOf({ 'lab/A': small({ files: with_('tokenizer_config.json', 'chat_template.jinja') }) });
    const get: typeof fetch = (url, init) => (/tokenizer_config|jinja/.test(String(url)) ? Promise.resolve(new Response('', { status: 500 })) : s.fetch(url, init));
    expect(await readModel(hubOf(s, get), 'lab/A')).not.toHaveProperty('template');
    const { architectures: _, ...unnamed } = small().configs[''] as Record<string, unknown>;
    expect(await read(small({ configs: { '': unnamed } }))).not.toHaveProperty('kind');
    expect(await read(small({ configs: { '': { ...unnamed, architectures: [7] } } }))).not.toHaveProperty('kind');
  });

  it('a model in a folder of its repo has its files there', async () => {
    const headers = { 'bf16/model.safetensors': small().headers?.['model.safetensors'] as Record<string, { dtype: string; shape: number[] }> };
    const repo = small({ files: ['config.json', 'model.safetensors', 'tokenizer_config.json'].map((f) => ({ path: `bf16/${f}`, size: 10 })), configs: { bf16: configJson('qwen3-8b') }, headers, json: { 'bf16/tokenizer_config.json': { chat_template: 'inside' } } });
    expect((await read(repo)).template).toBe('inside');
  });
});

describe('thinksBy', () => {
  it('by its template: whether it thinks when it is told nothing', () => {
    // Qwen3: thinks unless enable_thinking is given as false.
    expect(thinksBy('Qwen/Qwen3-8B', "{%- if enable_thinking is defined and enable_thinking is false %}{{- '<think>\\n\\n</think>' }}")).toBe(true);
    // Off unless asked for.
    expect(thinksBy('lab/A', "{%- set enable_thinking = enable_thinking | default(false) %}<think>")).toBe(false);
    expect(thinksBy('lab/A', "{%- if not reasoning_effort is defined %}{% set reasoning_effort = 'none' %}{% endif %}")).toBe(false);
    expect(thinksBy('lab/A', "{%- set reasoning_effort = 'medium' %}")).toBe(true);
    expect(thinksBy('lab/A', '{{ messages }}')).toBe(false);
  });

  it('without a template, by its name', () => {
    expect(thinksBy('lab/A-Instruct')).toBe(false);
    expect(thinksBy('deepseek-ai/DeepSeek-V4-Flash')).toBe(true);
  });
});
