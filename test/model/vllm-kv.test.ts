import { readFileSync } from 'node:fs';
import path from 'node:path';
import { describe, expect, it } from 'vitest';
import { kvLayoutOf } from '../../src/model/kv';
import { factsFromHfConfig } from '../../src/model/hf-config';
import type { KvLayout } from '../../src/model/types';
import { CACHE_BYTES, tokenBytes, vllmKvPlan } from '../../src/model/vllm-kv';

const GiB = 1024 ** 3;
const facts = (name: string) => factsFromHfConfig(JSON.parse(readFileSync(path.join('test', 'fixtures', 'hf', 'configs', `${name}.json`), 'utf8')));
/** vLLM prints GiB with two decimals. */
const gib2 = (bytes: number) => Math.round((bytes / GiB) * 100) / 100;

describe('vLLM KV planner against real RTX 5090 logs (test/fixtures/rtx5090)', () => {
  const qwen = kvLayoutOf(facts('qwen3.8-27b-nvfp4')).layout;
  const log = readFileSync(path.join('test', 'fixtures', 'rtx5090', 'qwen3.8-27b-nvfp4.log'), 'utf8');

  it('Qwen3.8-27B: 16 attention layers (4 × 256 KV heads) and 48 gated-delta states (conv bf16, SSM f32)', () => {
    expect(qwen.groups).toEqual([{ layers: 16, kvHeads: 4, keyLength: 256, valueLength: 256 }]);
    expect(qwen.recurrentLayers).toBe(48);
    // conv: 3 × (2 × 16 × 128 + 48 × 128) = 30720 values; SSM: 48 × 128 × 128.
    expect(qwen.recurrentState).toEqual({ convElems: 30720, ssmElems: 786432, convBytes: 2, ssmBytes: 4 });
  });

  it('block of 784 tokens (bf16) / 1568 (fp8) so one page holds a 3.06 MiB state; groups of 16 layers', () => {
    const bf16 = vllmKvPlan(qwen, { elem: 2, tp: 1, batchedTokens: 2048 });
    expect(bf16).toMatchObject({ pageBytes: 784 * 4096, groupSize: 16, blockBytes: 16 * 784 * 4096, paddingLayers: 0 });
    expect(bf16?.buckets).toEqual([
      { kind: 'full', layers: 16, groups: 1, blockTokens: 784 },
      { kind: 'state', layers: 48, groups: 3, blockTokens: 1 },
    ]);
    expect(vllmKvPlan(qwen, { elem: 1, tp: 1, batchedTokens: 2048 })?.pageBytes).toBe(1568 * 2048);
  });

  it('"To serve at least one request with the model’s max seq len (N), (X GiB KV cache is needed…": all 13, bf16 or fp8 cache', () => {
    const errors = [...log.matchAll(/max seq len \((\d+)\), \(([\d.]+) GiB KV cache is needed/g)].map((m) => [Number(m[1]), Number(m[2])] as const);
    expect(errors).toHaveLength(13);
    const bf16 = vllmKvPlan(qwen, { elem: 2, tp: 1, batchedTokens: 2048 });
    const fp8 = vllmKvPlan(qwen, { elem: 1, tp: 1, batchedTokens: 2048 });
    // The tunes tried both caches: every message is exactly one of the two.
    for (const [len, gib] of errors) {
      const both = [gib2(bf16?.bytesPerRequest(len) as number), gib2(fp8?.bytesPerRequest(len) as number)];
      expect([len, both.filter((x) => x === gib).length]).toEqual([len, 1]);
    }
    expect(gib2(bf16?.bytesPerRequest(155648) as number)).toBe(9.81);
    expect(gib2(fp8?.bytesPerRequest(262144) as number)).toBe(8.33);
  });

  it('"Available KV cache memory: 6.24 GiB" → "Maximum concurrency for 5,120 tokens per request: 10.00x"', () => {
    expect(log).toContain('Available KV cache memory: 6.24 GiB');
    expect(log).toContain('Maximum concurrency for 5,120 tokens per request: 10.00x');
    const plan = vllmKvPlan(qwen, { elem: 2, tp: 1, batchedTokens: 2048 });
    // 130 blocks of 16 × 3 211 264 B; a request takes 7 attention blocks + 3 groups × 2 states.
    expect(plan?.blocksPerRequest(5120)).toBe(13);
    expect(plan?.concurrency(6.24 * GiB, 5120)).toBe(10);
  });
});

describe('vLLM KV planner: other layouts', () => {
  it('Inkling: blocks of 4 tokens for the convolutions, which are as large as 16 of the others', () => {
    const layout = (whole: boolean): KvLayout => ({
      groups: [
        { layers: 40, kvHeads: 8, keyLength: 128, valueLength: 128, window: 1024 },
        { layers: 48, kvHeads: whole ? 1 : 8, keyLength: 0, valueLength: 0, window: 4, block: 4, bytes: whole ? 16_384 : 2048 },
        { layers: 8, kvHeads: 8, keyLength: 128, valueLength: 128 },
      ],
      recurrentLayers: 0,
      recurrentBytesPerSeq: 0,
    });
    const plan = vllmKvPlan(layout(true), { elem: 2, tp: 1, batchedTokens: 8192 });
    expect(plan).toMatchObject({ pageBytes: 65_536, groupSize: 8, fixedBlocks: 0 });
    expect(plan?.buckets.map((b) => [b.groups, b.blockTokens])).toEqual([
      [5, 16],
      [6, 4],
      [1, 16],
    ]);
    // Divided over the cards or whole on each, the other caches' blocks grow to the convolutions' size.
    expect(vllmKvPlan(layout(false), { elem: 2, tp: 4, batchedTokens: 8192 })?.pageBytes).toBe(16_384);
    expect(vllmKvPlan(layout(true), { elem: 2, tp: 4, batchedTokens: 8192 })?.buckets.map((b) => b.blockTokens)).toEqual([64, 4, 64]);
  });

  it('dense GQA: one group of every layer, blocks of 16', () => {
    const llama: KvLayout = { groups: [{ layers: 80, kvHeads: 8, keyLength: 128, valueLength: 128 }], recurrentLayers: 0, recurrentBytesPerSeq: 0 };
    const p = vllmKvPlan(llama, { elem: 2, tp: 4, batchedTokens: 2048 });
    expect(p).toMatchObject({ pageBytes: 16 * 2 * 256 * 2, groupSize: 80, paddingLayers: 0 });
    expect(p?.bytesPerRequest(1000)).toBe(63 * 16 * 80 * 2 * 256 * 2);
  });

  it('sliding window + full (Gemma 3: 52 + 10): groups of 10, the window layers padded to 60; Gemma 4: the wider SWA page sets the block', () => {
    const gemma3 = kvLayoutOf(facts('gemma-3-27b-it')).layout;
    const p = vllmKvPlan(gemma3, { elem: 2, tp: 1, batchedTokens: 2048 });
    expect(p).toMatchObject({ groupSize: 10, paddingLayers: 8 });
    // 1 full group: cdiv(32768, 16); 6 window groups: cdiv(min(1023 + 2048, 32768), 16) + 1.
    expect(p?.blocksPerRequest(32768)).toBe(2048 + 6 * (192 + 1));
    const gemma4 = vllmKvPlan(kvLayoutOf(facts('gemma-4-31b-it')).layout, { elem: 2, tp: 1, batchedTokens: 2048 });
    // SWA: 16 × 512 values per token; global: 4 × 1024, half as wide → blocks of 32 tokens.
    expect(gemma4?.buckets).toEqual([
      { kind: 'window', layers: 50, groups: 5, blockTokens: 16, window: 1024 },
      { kind: 'full', layers: 10, groups: 1, blockTokens: 32 },
    ]);
  });

  it('groups with the same bytes per token share one bucket (8 heads × 128 and 4 heads × 256)', () => {
    const mixed: KvLayout = {
      groups: [
        { layers: 3, kvHeads: 8, keyLength: 128, valueLength: 128 },
        { layers: 5, kvHeads: 4, keyLength: 256, valueLength: 256 },
      ],
      recurrentLayers: 0,
      recurrentBytesPerSeq: 0,
    };
    expect(vllmKvPlan(mixed, { elem: 2, tp: 1, batchedTokens: 2048 })?.buckets).toEqual([{ kind: 'full', layers: 8, groups: 1, blockTokens: 16 }]);
  });

  it('MLA keeps its latent on every GPU; 1 state per request without prefix caching; nothing cached → no plan', () => {
    const ds = kvLayoutOf(facts('deepseek-v3')).layout;
    expect(vllmKvPlan(ds, { elem: 2, tp: 8, batchedTokens: 8192 })?.pageBytes).toBe(16 * 576 * 2);
    const ssm: KvLayout = { groups: [], recurrentLayers: 4, recurrentBytesPerSeq: 0, recurrentState: { convElems: 10, ssmElems: 100, convBytes: 2, ssmBytes: 4 } };
    const p = vllmKvPlan(ssm, { elem: 2, tp: 2, batchedTokens: 2048, prefixCaching: false });
    expect(p).toMatchObject({ pageBytes: 210, groupSize: 4 });
    expect(p?.bytesPerRequest(100000)).toBe(210 * 4);
    expect(vllmKvPlan({ groups: [], recurrentLayers: 0, recurrentBytesPerSeq: 0 }, { elem: 2, tp: 1, batchedTokens: 2048 })).toBeUndefined();
    // Recurrent layers without a state shape (GGUF facts) are left out.
    expect(vllmKvPlan({ groups: [], recurrentLayers: 4, recurrentBytesPerSeq: 1 }, { elem: 2, tp: 1, batchedTokens: 2048 })).toBeUndefined();
  });
});

describe('tokenBytes', () => {
  const layer = { layers: 1, kvHeads: 1, keyLength: 512, valueLength: 0 };

  it('one shared latent stays whole on every card; its FP8 entry has scales; entries can stand for several tokens', () => {
    expect(tokenBytes(layer, 2, 8, true)).toBe(1024);
    expect(tokenBytes({ ...layer, fp8: 584 }, 1, 8, true)).toBe(584);
    expect(tokenBytes({ ...layer, fp8: 584 }, 2, 8, true)).toBe(1024);
    expect(tokenBytes({ ...layer, every: 4, index: { heads: 1, size: 32 } }, 2, 8, true)).toBe(1024 / 4 + 64);
  });

  it('a latent in 4 bits keeps its positions in FP8; the plain values of heads are 9 bytes for 16', () => {
    // vLLM's nvfp4_ds_mla: 512 values of the latent and 64 of positions in 352 bytes.
    expect(tokenBytes({ ...layer, keyLength: 576, fp8: 656 }, CACHE_BYTES.nvfp4, 8, true)).toBe(352);
    expect(tokenBytes({ layers: 1, kvHeads: 4, keyLength: 128, valueLength: 128 }, CACHE_BYTES.nvfp4, 1)).toBe(4 * 144);
  });

  it('search keys take what they are told to, or what their own format takes', () => {
    const keyed = { ...layer, index: { heads: 2, size: 128 } };
    expect(tokenBytes(keyed, 2, 1)).toBe(1024 + 2 * 128 * 2);
    expect(tokenBytes(keyed, 2, 1, false, 1)).toBe(1024 + 2 * 128);
    // DeepSeek's are FP8 whatever is said.
    expect(tokenBytes({ ...layer, index: { heads: 1, size: 128, bytes: 132 } }, 2, 1, false, 2)).toBe(1024 + 132);
  });

  it('sums kept in FP32 have their own size, whatever the cache; heads are split over the cards, at least one each', () => {
    expect(tokenBytes({ ...layer, bytes: 8192 }, 1, 4)).toBe(8192);
    const heads = { layers: 1, kvHeads: 4, keyLength: 128, valueLength: 128, index: { heads: 4, size: 128 } };
    expect(tokenBytes(heads, 2, 2)).toBe(2 * 256 * 2 + 2 * 128 * 2);
    expect(tokenBytes(heads, 2, 8)).toBe(256 * 2 + 128 * 2);
  });
});

describe('vLLM KV planner: attention and states in one row', () => {
  const kv = (repo: string) => factsFromHfConfig(JSON.parse(readFileSync(path.join('data', 'models', repo, 'config.json'), 'utf8'))).kv as KvLayout;

  it('Qwen3.8-Flash-Next: every layer that keeps tokens, its search keys and as many states as fit', () => {
    const plan = vllmKvPlan(kv('Qwen__Qwen3.8-Flash-Next'), { elem: 2, tp: 1, batchedTokens: 8192 });
    // A state of 3 207 168 bytes fits the tokens of 1 568 (2 × 2 × 256 values of 2 bytes each); the keys add 32 values a token.
    expect(plan).toMatchObject({ pageBytes: 1568 * 2048, blockBytes: 12 * 1568 * (2048 + 64), groupSize: 12, paddingLayers: 0 });
    expect(plan?.buckets).toEqual([
      { kind: 'full', layers: 12, groups: 1, blockTokens: 1568 },
      { kind: 'state', layers: 36, groups: 3, blockTokens: 1 },
    ]);
    // Two of each state (3 rows of layers and the word table's), a ring, and the tokens.
    expect(plan?.fixedBlocks).toBe(9);
    expect(plan?.blocksPerRequest(1568)).toBe(10);
    expect(plan?.blocksPerRequest(1569)).toBe(11);
    expect(plan?.bytesPerRequest(1568)).toBe(10 * 12 * 1568 * (2048 + 64));
    expect(plan?.concurrency(100 * 12 * 1568 * (2048 + 64), 1568)).toBe(10);
  });

  it('GLM-5.3-Flash: 34 states of 4.3 MB need four rows of 11, blocks grow by 128 tokens for a latent', () => {
    const plan = vllmKvPlan(kv('zai-org__GLM-5.3-Flash'), { elem: 2, tp: 1, batchedTokens: 8192 });
    const latent = tokenBytes({ ...(kv('zai-org__GLM-5.3-Flash').groups[0] as KvLayout['groups'][number]), index: { heads: 1, size: 0 } }, 2, 1, true);
    expect((plan?.pageBytes as number) % (128 * latent)).toBe(0);
    expect(plan?.pageBytes).toBeGreaterThanOrEqual(73_728 * 2 + 1_048_576 * 4);
    expect((plan?.pageBytes as number) - 128 * latent).toBeLessThan(73_728 * 2 + 1_048_576 * 4);
    expect(plan?.buckets[1]).toMatchObject({ layers: 34, groups: 4 });
    expect(plan?.fixedBlocks).toBe(9);
  });

  it('a layout that names no rows of its own has none; without prefix caching one state is enough', () => {
    const { own: _, ...bare } = kv('Qwen__Qwen3.8-Flash-Next');
    expect(vllmKvPlan(bare, { elem: 2, tp: 1, batchedTokens: 8192 })?.fixedBlocks).toBe(6);
    expect(vllmKvPlan(bare, { elem: 2, tp: 1, batchedTokens: 8192, prefixCaching: false })?.fixedBlocks).toBe(3);
  });

  it('Kimi K3 without search keys: groups of its 24 attention layers, blocks in steps of 128 tokens', () => {
    const plan = vllmKvPlan(kv('moonshotai__Kimi-K3'), { elem: 2, tp: 8, batchedTokens: 8192 });
    // The latent stays whole on every card, a state is split over the eight: 814 080 bytes in 768 tokens of 1 152.
    expect(plan).toMatchObject({ groupSize: 24, pageBytes: 768 * 1152, blockBytes: 24 * 768 * 1152, fixedBlocks: 6, paddingLayers: 3 });
  });
});
