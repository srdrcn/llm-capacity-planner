import { describe, expect, it } from 'vitest';
import { readRecipe, recipeList, RECIPES, type Recipe, type RecipeList } from '../../src/web/recipe';
import { cardNamed, outside, type Page } from '../helpers/live';

const at = (path: string) => `${RECIPES}/${path}.json`;
const profile = (display_name: string, compute_arch: string, generation = 'blackwell', brand = 'NVIDIA') => ({ brand, generation, compute_arch, display_name });
const TAXONOMY = {
  hardware_profiles: {
    h100: profile('H100', 'sm90', 'hopper'),
    h200: profile('H200', 'sm90', 'hopper'),
    b200: profile('B200', 'sm100'),
    gb200: profile('GB200 NVL4', 'sm100'),
    b300: profile('B300', 'sm103'),
    rtx_pro_6000: profile('RTX Pro 6000', 'sm120'),
    rtx_pro_6000_8x: profile('RTX Pro 6000 8x', 'sm120'),
    rtx_5090: profile('RTX 5090', 'sm120'),
    dgx_spark_gb10: profile('DGX Spark (GB10)', 'sm121'),
    mi355x: profile('MI355X', 'gfx950', 'cdna4', 'AMD'),
  },
};
const PARSERS = { tool_calling: { args: ['--enable-auto-tool-choice', '--tool-call-parser', 'qwen4'] }, reasoning: { args: ['--reasoning-parser', 'qwen4'] } };

/** Cut-outs of real recipes. */
const FILES: Record<string, unknown> = {
  'lab/A-9B': {
    meta: { date_updated: '2026-12-23', default_variant: { hopper: 'default', rtx_pro_6000: 'nvfp4', b200: 'bf16', amd: 'quark' }, hardware: { h200: 'verified', h100: 'supported', b200: 'verified', gb200: 'verified', rtx_pro_6000: 'verified', dgx_spark_gb10: 'verified', mi355x: 'verified' } },
    model: { min_vllm_version: '0.36.0', base_args: ['--trust-remote-code', '--enable-prefix-caching'], base_env: { VLLM_ENGINE_READY_TIMEOUT_S: 3600, OTHER: '$(rm -rf ~)' } },
    features: PARSERS,
    variants: {
      default: { model_id: 'lab/A-9B-FP8', precision: 'fp8' },
      nvfp4: { model_id: 'RedHat/A-9B-NVFP4', precision: 'nvfp4', supported_hardware: ['arch:sm100', 'arch:gfx950'] },
      quark: { model_id: 'amd/A-9B-MXFP4', precision: 'mxfp4', supported_hardware: ['mi355x'] },
      odd: { model_id: '../../etc', precision: 'fp8' },
      unsaid: { model_id: 'lab/A-9B-Q' },
      bf16: { precision: 'bf16' },
    },
    hardware_overrides: { hopper: { extra_args: ['--kv-cache-dtype', 'nvfp4', '--attention-config.indexer_kv_dtype', 'fp8'] }, blackwell: { extra_args: ['--kv-cache-dtype=fp8_e4m3'], extra_env: { VLLM_ENGINE_READY_TIMEOUT_S: 6000 } } },
  },
};
FILES['lab/A-9B-FP8'] = { ...(FILES['lab/A-9B'] as object), meta: { ...(FILES['lab/A-9B'] as { meta: object }).meta, derived_from: 'lab/A-9B' }, variants: { default: { precision: 'fp8', supported_hardware: ['arch:sm90', 'rtx_pro_6000_8x'] } } };

/** The site with these recipes on it; a page may be anything a site answers. */
async function site(files: Record<string, unknown> = FILES, pages: Record<string, Page | undefined> = {}, ids = Object.keys(files)): Promise<{ get: typeof fetch; all: RecipeList; seen: string[] }> {
  const seen: string[] = [];
  const get = outside({ [at('models')]: JSON.stringify(ids.map((hf_id) => ({ hf_id }))), [at('taxonomy')]: JSON.stringify(TAXONOMY), ...Object.fromEntries(Object.entries(files).map(([id, f]) => [at(id), JSON.stringify(f)])), ...pages }, seen);
  return { get, all: await recipeList(get), seen };
}
async function recipe(names: string[], files?: Record<string, unknown>): Promise<Recipe> {
  const s = await site(files);
  return (await readRecipe(s.get, s.all, names)) as Recipe;
}
const on = (r: Recipe, card: string) => r.on(cardNamed(card).gpu);
/** A recipe with these settings, on the B200. */
const settingsOf = async (base_args: unknown[], more: object = {}) => on(await recipe(['lab/A'], { 'lab/A': { meta: { hardware: { b200: 'verified' } }, model: { base_args }, ...more } }), 'B200');

describe('recipeList', () => {
  it('the models with a recipe, and the NVIDIA hardware with the generation of its chip', async () => {
    const { all } = await site();
    expect(all.ids).toEqual(['lab/A-9B', 'lab/A-9B-FP8']);
    expect(all.profiles.map((p) => [p.key, p.arch])).toEqual([['h100', 'sm90'], ['h200', 'sm90'], ['b200', 'sm100'], ['gb200', 'sm100'], ['b300', 'sm100'], ['rtx_pro_6000', 'sm120'], ['rtx_pro_6000_8x', 'sm120'], ['rtx_5090', 'sm120'], ['dgx_spark_gb10', null]]);
    expect(all.profiles[0]).toMatchObject({ name: 'H100', generation: 'hopper' });
  });

  it('goes on without what a list leaves out, and fails when nothing is left of it', async () => {
    const lists = (models: unknown, profiles: unknown) => recipeList(outside({ [at('models')]: JSON.stringify(models), [at('taxonomy')]: JSON.stringify({ hardware_profiles: profiles }) }));
    expect(await lists([{ hf_id: 'a/b' }, { hf_id: '../c/d' }, { id: 1 }, 7], { x1: { brand: 'NVIDIA' }, x2: null })).toEqual({ ids: ['a/b'], profiles: [{ key: 'x1', name: 'x1', generation: '', chip: '', arch: null }] });
    await expect(lists({}, TAXONOMY.hardware_profiles)).rejects.toThrow('nothing usable');
    await expect(lists([{ hf_id: 'a/b' }], [])).rejects.toThrow('nothing usable');
    await expect(recipeList(outside())).rejects.toThrow('HTTP 404');
  });
});

describe('which recipe', () => {
  it('that of the checkpoint, else that of the model it was asked for by, whatever the account', async () => {
    expect(await recipe(['mirror/a-9b-FP8', 'lab/A-9B'])).toMatchObject({ id: 'lab/A-9B-FP8', exact: true, page: `${RECIPES}/lab/A-9B-FP8` });
    expect(await recipe(['mirror/A-9B-AWQ', 'lab/A-9B'])).toMatchObject({ id: 'lab/A-9B', exact: false });
    expect(await recipe(['lab/B', 'lab/B'])).toBeUndefined();
  });

  it('of two accounts the one named, but not one that speaks of other makers’ cards only', async () => {
    const here = (hardware: object) => ({ meta: { hardware } });
    const both = { 'one/A': here({ h100: 'verified' }), 'two/A': here({ h100: 'verified' }) };
    expect((await recipe(['two/A'], both)).id).toBe('two/A');
    expect((await recipe(['two/A'], { ...both, 'two/A': here({ mi355x: 'verified' }) })).id).toBe('one/A');
    expect((await recipe(['two/A'], { 'one/A': here({}), 'two/A': here({}) })).id).toBe('two/A');
  });

  it('one that cannot be read is as good as none; a checkpoint does without the model it was made from', async () => {
    const s = await site(FILES, { [at('lab/A-9B')]: new Error('no route') });
    expect(await readRecipe(s.get, s.all, ['lab/A-9B'])).toBeUndefined();
    expect((await readRecipe(s.get, s.all, ['lab/A-9B-FP8']))?.checkpoints).toEqual([]);
    const self = { 'lab/A': { meta: { derived_from: 'lab/A' } } };
    const again = await site(self);
    expect(await readRecipe(again.get, again.all, ['lab/A'])).toMatchObject({ tried: [], checkpoints: [] });
    expect(again.seen.filter((u) => u === at('lab/A'))).toHaveLength(1);
  });
});

describe('what a recipe says', () => {
  it('when it changed, what release it needs, where it was tried, and the checkpoints for our cards', async () => {
    const r = await recipe(['lab/A-9B-FP8']);
    // As far as this checkpoint is for: its own list of hardware.
    expect(r).toMatchObject({ updated: '2026-12-23', from: '0.36.0', tried: ['H200'] });
    expect(r.checkpoints).toEqual([{ id: 'lab/A-9B-FP8', format: 'fp8' }, { id: 'RedHat/A-9B-NVFP4', format: 'nvfp4' }]);
    expect((await recipe(['lab/A-9B'])).tried).toEqual(['H200', 'B200', 'GB200 NVL4', 'RTX Pro 6000', 'DGX Spark (GB10)']);
    const odd = await recipe(['lab/A'], { 'lab/A': { meta: { date_updated: 'yesterday' }, model: { min_vllm_version: 'nightly' }, variants: [] } });
    expect(odd).not.toHaveProperty('updated');
    expect(odd).not.toHaveProperty('from');
  });

  it('the files they use on a card, where they name some: by its generation or by itself', async () => {
    const [fp8, nvfp4] = [{ id: 'lab/A-9B-FP8', format: 'fp8' }, { id: 'RedHat/A-9B-NVFP4', format: 'nvfp4' }];
    for (const name of ['lab/A-9B', 'lab/A-9B-FP8']) {
      const r = await recipe([name]);
      expect([on(r, 'H100').instead, on(r, 'H200').instead, on(r, 'RTX PRO 6000').instead], name).toEqual([fp8, fp8, nvfp4]);
      // Nothing is said of these, or that they use the model's own.
      for (const card of ['RTX 5090', 'B200', 'A100']) expect(on(r, card), `${name} ${card}`).not.toHaveProperty('instead');
    }
    const odd = await recipe(['lab/A'], { 'lab/A': { meta: { default_variant: 'default' }, variants: { default: { model_id: 'lab/B', precision: 'fp8' } } } });
    expect(on(odd, 'H100')).not.toHaveProperty('instead');
  });

  it('whether they show how to guess words ahead', async () => {
    expect(await recipe(['lab/A-9B'])).not.toHaveProperty('drafts');
    expect(await recipe(['lab/A'], { 'lab/A': { features: { spec_decoding: { args: [] } } } })).toMatchObject({ drafts: true });
  });

  it('a card is this card, whatever their number, or one of its generation', async () => {
    const r = await recipe(['lab/A-9B']);
    expect(on(r, 'H200').tried).toEqual({ name: 'H200', own: true });
    expect(on(r, 'H100').tried).toEqual({ name: 'H200', own: false });
    expect(on(r, 'B300').tried).toEqual({ name: 'B200', own: false });
    expect(on(r, 'RTX 5090').tried).toEqual({ name: 'RTX Pro 6000', own: false });
    expect(on(r, 'A100')).not.toHaveProperty('tried');
    const many = await recipe(['lab/A'], { 'lab/A': { meta: { hardware: { rtx_pro_6000_8x: 'verified' } } } });
    expect(on(many, 'RTX PRO 6000').tried).toEqual({ name: 'RTX Pro 6000 8x', own: true });
    // A card nobody knows the generation of.
    expect(r.on({ id: 'r200', name: 'R200' })).toMatchObject({ refused: false });
  });

  it('where it does not run: on this very card, unless it was seen to on a sister', async () => {
    const r = await recipe(['lab/A'], { 'lab/A': { meta: { hardware: { b200: 'unsupported', rtx_5090: 'unsupported', rtx_pro_6000: 'verified' } } } });
    expect(['B200', 'B300', 'RTX 5090', 'H100'].map((c) => on(r, c).refused)).toEqual([true, false, false, false]);
  });

  it('how it keeps conversations, for the generations it speaks of', async () => {
    const r = await recipe(['lab/A-9B']);
    expect(on(r, 'H100').cache).toEqual({ format: 'nvfp4', keys: 1, args: ['--kv-cache-dtype nvfp4', '--attention-config.indexer_kv_dtype fp8'] });
    expect(on(r, 'B200').cache).toEqual({ format: 'fp8', args: ['--kv-cache-dtype fp8_e4m3'] });
    expect(on(r, 'A100')).not.toHaveProperty('cache');
    expect(await settingsOf(['--kv-cache-dtype', 'auto'])).not.toHaveProperty('cache');
    // It is the model's way, whatever checkpoint of it was tried there.
    expect(on(await recipe(['lab/A-9B-FP8']), 'B200')).toMatchObject({ cache: { format: 'fp8' } });
  });

  it('what a format was run with goes with it: the format of queries and search keys, the kernels', async () => {
    const cache = async (...args: string[]) => (await settingsOf(['--kv-cache-dtype', 'fp8', ...args])).cache;
    // Kimi K3: settings of attention may come all together.
    expect(await cache('--attention-config', '{"use_prefill_query_quantization":true,"mla_prefill_backend":"TOKENSPEED_MLA","other":1}', '--attention-backend', 'TOKENSPEED_MLA')).toEqual({
      format: 'fp8',
      args: ['--kv-cache-dtype fp8', '--attention-config.use_prefill_query_quantization true', '--attention-config.mla_prefill_backend TOKENSPEED_MLA', '--attention-backend TOKENSPEED_MLA'],
    });
    expect(await cache('--attention-config={"indexer_kv_dtype":"mxfp4"}')).toEqual({ format: 'fp8', keys: 0.53125, args: ['--kv-cache-dtype fp8', '--attention-config.indexer_kv_dtype mxfp4'] });
    expect(await cache('--attention-config.indexer_kv_dtype', 'nvfp4')).toMatchObject({ keys: 0.5625 });
    // The later one counts, however it is written; what is no JSON, or no plain word, is left out.
    expect(await cache('--attention-config', '{"backend":"A"}', '--attention-config.backend', 'B')).toMatchObject({ args: ['--kv-cache-dtype fp8', '--attention-config.backend B'] });
    for (const bad of ['{"backend"', '["backend"]', '{"backend":"a; id"}', '{"backend":{"a":1}}']) expect(await cache('--attention-config', bad), bad).toEqual({ format: 'fp8', args: ['--kv-cache-dtype fp8'] });
  });
});

describe('what goes into the start command', () => {
  it('parsers and what the model needs to be read, never what changes memory or speed', async () => {
    const r = await recipe(['lab/A-9B']);
    expect(on(r, 'H200').args).toEqual(['--reasoning-parser qwen4', '--tool-call-parser qwen4', '--trust-remote-code', '--enable-auto-tool-choice']);
    // The wait of the generation goes over that of the model; other variables are not taken.
    expect([on(r, 'H200').env, on(r, 'B200').env]).toEqual([['VLLM_ENGINE_READY_TIMEOUT_S=3600'], ['VLLM_ENGINE_READY_TIMEOUT_S=6000']]);
    expect((await settingsOf(['--max-model-len', '4096', '--gpu-memory-utilization', 0.9, '--tensor-parallel-size', 8])).args).toEqual([]);
  });

  it('however a setting is written; the later one counts', async () => {
    expect((await settingsOf(['--tokenizer_mode', 'mistral', '--config-format=mistral', '--load_format', 'mistral'])).args).toEqual(['--tokenizer-mode mistral', '--config-format mistral', '--load-format mistral']);
    expect((await settingsOf(['--tokenizer-mode', 'slow'], { variants: { default: { extra_args: ['--tokenizer-mode=mistral'], hardware_overrides: { b200: { extra_args: ['--reasoning-parser', 'own'] } } } } })).args).toEqual(['--tokenizer-mode mistral', '--reasoning-parser own']);
    expect((await settingsOf(['--load-format', 'fastsafetensors', '--chat-template-content-format=string'])).args).toEqual(['--chat-template-content-format string']);
    // A flag at the end, or before another, has no value.
    expect((await settingsOf(['--tokenizer-mode', '--trust-remote-code', '--reasoning-parser'])).args).toEqual(['--trust-remote-code']);
  });

  it('only plain words: people paste it into a shell', async () => {
    for (const bad of ['a; rm -rf ~', '$(id)', '`id`', 'a b', '/etc/passwd', "'x'", 'a\nb', '-x', '{"a":1}']) expect((await settingsOf(['--reasoning-parser', bad, `--tool-call-parser=${bad}`, '--enable-auto-tool-choice'])).args, bad).toEqual([]);
    expect((await settingsOf([], { variants: { default: { extra_env: { VLLM_ENGINE_READY_TIMEOUT_S: '1; id' } } } })).env).toEqual([]);
  });

  it('no parser that comes in a file of its own, and no tools without a parser for them', async () => {
    expect((await settingsOf(['--reasoning-parser-plugin', 'nano.py', '--reasoning-parser', 'nano', '--tool-parser-plugin=x.py', '--tool-call-parser', 'x', '--enable-auto-tool-choice'])).args).toEqual([]);
  });
});
