import { readFileSync } from 'node:fs';
import path from 'node:path';
import { describe, expect, it } from 'vitest';
import { factsFromHfConfig } from '../../src/model/hf-config';
import type { KvLayout, ModelFactsEx } from '../../src/model/types';
import { CACHE_BYTES, vllmKvPlan } from '../../src/model/vllm-kv';
import { cardRoom, conversationOf, limitsOn, type RoomModel } from '../../src/planner/room';

const MIB = 1024 * 1024;

interface StartUps {
  cards: Record<string, number>;
  models: Record<string, { config: unknown; weights: number; gap: [number, number]; nvfp4Cache?: boolean }>;
  runs: [card: string, model: string, tokens: number][];
}
const seen = JSON.parse(readFileSync(path.join('test', 'fixtures', 'startups', 'vllm-0.36.json'), 'utf8')) as StartUps;

/** The tokens vLLM would report, by the calculation: likely, and in the worst case it allows for. */
function reported(card: string, repo: string): { likely: number; least: number } {
  const m = seen.models[repo] as StartUps['models'][string];
  const mib = seen.cards[card] as number;
  const { visionEncoder: _, ...facts } = factsFromHfConfig(m.config);
  const layout = facts.kv as KvLayout;
  const gpu = { name: card, totalMiB: mib, cudaMiB: { min: mib - 520, max: mib - 300 } };
  // Where conversations are kept in 4 bits, their search keys are in FP8.
  const [elem, keys] = m.nvfp4Cache ? [CACHE_BYTES.nvfp4, 1] : [CACHE_BYTES.bf16, 2];
  const limits = { ...limitsOn(gpu, 1), maxSeqs: 256 };
  const room = cardRoom({ facts, layout, formatGapShare: m.gap[0], formatGapFixedMiB: m.gap[1] }, { perGpuBytes: m.weights, mlaAbsorbedBytes: { min: 0, max: 0 } }, gpu, { tp: 1, elem, keys, limits });
  // vLLM's line counts the tokens a sliding-window layer still holds for the running steps in every request.
  const inFlight = 2 * limits.batchedTokens;
  const plan = vllmKvPlan(layout, { elem, keys, tp: 1, batchedTokens: inFlight, prefixCaching: false });
  const windows = conversationOf(layout, elem, 1, keys).groups.reduce((a, g) => a + (g.window ? g.perToken : 0), 0) * inFlight;
  const tokens = (bytes: number) => (plan?.concurrency(bytes + windows, 4096) as number) * 4096;
  return { likely: tokens(room.room?.total ?? 0), least: tokens(room.least) };
}

describe('the memory left for conversations, against 25 start-ups of vLLM 0.36 (FastGPU)', () => {
  const all = seen.runs.map(([card, repo, tokens]) => ({ card, repo, tokens, ...reported(card, repo) }));

  it('the likely figure is within 2 % for half of them, and within 6 % for all on the H100 and the RTX PRO 6000', () => {
    const off = all.map((r) => Math.abs(r.likely / r.tokens - 1)).sort((a, b) => a - b);
    expect(off).toHaveLength(25);
    expect(off[12]).toBeLessThan(0.02);
    const large = all.filter((r) => r.card === 'H100-SXM' || r.card === 'RTX-PRO-6000');
    expect(large).toHaveLength(12);
    for (const r of large) expect(Math.abs(r.likely / r.tokens - 1), `${r.repo} on ${r.card}`).toBeLessThan(0.06);
  });

  it('where little is left, the likely figure may be off either way, but the least one never promises more than there was', () => {
    for (const r of all) expect(r.least / r.tokens, `${r.repo} on ${r.card}`).toBeLessThan(1);
    // The widest miss: 65 of the A100's 80 GB are weights.
    const worst = [...all].sort((a, b) => b.likely / b.tokens - a.likely / a.tokens)[0];
    expect(worst).toMatchObject({ card: 'A100-80GB', repo: 'openai/gpt-oss-120b' });
    expect((worst?.likely ?? 0) / (worst?.tokens ?? 1)).toBeLessThan(1.6);
  });

  it('Qwen4 keeps tokens, search keys and states in rows of one size: 10 of them for 4,096 tokens, as its three logs say', () => {
    const layout = factsFromHfConfig(seen.models['Qwen/Qwen4-35B-A3B-FP8']?.config).kv as KvLayout;
    const plan = vllmKvPlan(layout, { elem: CACHE_BYTES.nvfp4, keys: 1, tp: 1, batchedTokens: 8192, prefixCaching: false });
    expect(plan?.blocksPerRequest(4096)).toBe(10);
    const logs = seen.runs.filter(([, repo]) => repo.includes('Qwen4')).map(([, , tokens]) => (tokens / 4096) * 10);
    expect(logs.map((rows) => Math.round(rows))).toEqual([3229, 530, 4515]);
    for (const rows of logs) expect(Math.abs(rows - Math.round(rows))).toBeLessThan(0.003);
  });
});

describe('DeepSeek’s sparse search', () => {
  const gpu = { name: 'NVIDIA H200', totalMiB: 144_000, cudaMiB: { min: 143_400, max: 143_600 } };
  const room = (index?: { heads: number; size: number; bytes?: number }, contextLength?: number) => {
    const layout: KvLayout = { groups: [{ layers: 60, kvHeads: 1, keyLength: 576, valueLength: 0, ...(index ? { index } : {}) }], recurrentLayers: 0, recurrentBytesPerSeq: 0, latent: true };
    return cardRoom({ facts: { embeddingLength: 4096, vocabSize: 150_000, blockCount: 60, ...(contextLength ? { contextLength } : {}) }, layout, formatGapShare: 0 }, { perGpuBytes: 90e9, mlaAbsorbedBytes: { min: 0, max: 0 } }, gpu, { tp: 8, elem: 2 });
  };
  const keys = { heads: 1, size: 128, bytes: 132 };

  it('sets memory aside when the engine starts: for 40 prompts and the scores of every request', () => {
    const [plain, searching, short] = [room(), room(keys), room(keys, 32_000)];
    // 0.7 GiB for requests of 40,000 tokens, 1.75 for 200,000, and three quarters as much left free.
    const more = (r: typeof plain) => (r.kept - plain.kept) / 2 ** 30;
    expect(more(searching)).toBeGreaterThan((0.7 + 1.75) / 2);
    expect(more(searching)).toBeLessThan((1.75 * (0.7 + 1.75)) / 2);
    expect(more(short)).toBeLessThan(more(searching));
    expect(plain.least - searching.least).toBeGreaterThan(1788 * 2 ** 20);
    // Keys of the usual type are searched by other means.
    expect(room({ heads: 1, size: 128 }).kept).toBe(plain.kept);
  });
});

describe('limitsOn', () => {
  it('vLLM takes larger steps on cards of 70 GiB and more, but not on the A100', () => {
    const on = (name: string, mib: number) => limitsOn({ name, totalMiB: mib, cudaMiB: { min: mib - 500, max: mib - 300 } }, 1);
    expect(on('NVIDIA H100 SXM', 81559)).toEqual({ batchedTokens: 8192, maxSeqs: 1024 });
    expect(on('NVIDIA A100 80GB SXM', 81920)).toEqual({ batchedTokens: 2048, maxSeqs: 256 });
    expect(on('RTX 5090', 32607)).toEqual({ batchedTokens: 2048, maxSeqs: 256 });
    // Without the card's full memory, what CUDA shows of it.
    expect(limitsOn({ name: 'B200', cudaMiB: { min: 180_000, max: 182_000 } }, 1)).toEqual({ batchedTokens: 16384, maxSeqs: 1024 });
  });
});

describe('conversationOf', () => {
  it('ordinary attention: bytes per token, split over the cards; layers with the same window are one group', () => {
    const layout: KvLayout = {
      groups: [
        { layers: 10, kvHeads: 8, keyLength: 128, valueLength: 128 },
        { layers: 5, kvHeads: 4, keyLength: 128, valueLength: 128, window: 1024 },
        { layers: 5, kvHeads: 8, keyLength: 64, valueLength: 64, window: 1024 },
      ],
      recurrentLayers: 0,
      recurrentBytesPerSeq: 0,
    };
    expect(conversationOf(layout, 2, 1)).toEqual({
      fixed: 0,
      groups: [
        { window: null, perToken: 10 * 8 * 256 * 2 },
        { window: 1024, perToken: 5 * 4 * 256 * 2 + 5 * 8 * 128 * 2 },
      ],
    });
    expect(conversationOf(layout, 1, 2).groups[0]).toEqual({ window: null, perToken: (10 * 8 * 256) / 2 });
  });

  it('recurrent layers: two states each, and half of the last block, which is as large as a state', () => {
    // Qwen3.5-9B: 8 attention and 24 gated-delta layers; a block of 528 tokens holds a state of 2,146,304 bytes.
    const layout: KvLayout = { groups: [{ layers: 8, kvHeads: 4, keyLength: 256, valueLength: 256 }], recurrentLayers: 24, recurrentBytesPerSeq: 0, recurrentState: { convElems: 24576, ssmElems: 524288, convBytes: 2, ssmBytes: 4 } };
    const block = 8 * 528 * 4096;
    expect(conversationOf(layout, 2, 1)).toEqual({ fixed: block * (3 * 2 + 0.5), groups: [{ window: null, perToken: 8 * 4096 }] });
  });

  it('a window beside recurrent layers (LFM3) stays a window', () => {
    const layout: KvLayout = {
      groups: [
        { layers: 6, kvHeads: 4, keyLength: 128, valueLength: 128 },
        { layers: 5, kvHeads: 4, keyLength: 128, valueLength: 128, window: 256 },
      ],
      recurrentLayers: 13,
      recurrentBytesPerSeq: 0,
      recurrentState: { convElems: 13056, ssmElems: 524288, convBytes: 2, ssmBytes: 2 },
    };
    // Groups of 5 layers: 2 for the full ones (4 empty), 1 for the window, 3 for the states (2 empty).
    const block = 5 * 528 * 2048;
    expect(conversationOf(layout, 2, 1)).toEqual({
      fixed: block * (3 * 2 + 1.5),
      groups: [
        { window: null, perToken: 10 * 2048 },
        { window: 256, perToken: 5 * 2048 },
      ],
    });
  });
});

describe('cardRoom', () => {
  const layout: KvLayout = { groups: [{ layers: 36, kvHeads: 8, keyLength: 128, valueLength: 128 }], recurrentLayers: 0, recurrentBytesPerSeq: 0 };
  const facts: ModelFactsEx = { embeddingLength: 4096, feedForwardLength: 12288, blockCount: 36, vocabSize: 151936, headCount: 32 };
  const model: RoomModel = { facts, layout, formatGapShare: 0 };
  const h100 = { name: 'NVIDIA H100 SXM', totalMiB: 81559, cudaMiB: { min: 81039, max: 81259 } };
  const none = { min: 0, max: 0 };

  it('FP8 of sparse attention on Blackwell servers: plain bytes; elsewhere, and where entries are compressed, packed with scales', () => {
    const each = (config: object, elem: number, server?: boolean) => {
      const kv = factsFromHfConfig({ num_attention_heads: 64, hidden_size: 6144, kv_lora_rank: 512, ...config }).kv as KvLayout;
      return cardRoom({ ...model, layout: kv }, { perGpuBytes: 1e9, mlaAbsorbedBytes: none }, h100, { tp: 8, elem, ...(server === undefined ? {} : { server }) }).room?.groups.at(-1)?.perToken;
    };
    // GLM-5.4: 106 passes, 28 of them with a search of their own.
    const glm = { num_hidden_layers: 106, index_head_dim: 128, index_topk: 2048, indexer_types: Array.from({ length: 106 }, (_, i) => (i < 28 ? 'full' : 'shared')) };
    const keys = 28 * 132;
    expect([each(glm, 1), each(glm, 1, false), each(glm, 1, true)]).toEqual([106 * 656 + keys, 106 * 656 + keys, 106 * 576 + keys]);
    expect([each(glm, 2, true), each(glm, CACHE_BYTES.nvfp4, true)]).toEqual([106 * 576 * 2 + keys, 106 * 352 + keys]);
    const v4 = { num_hidden_layers: 4, qk_rope_head_dim: 0, index_head_dim: 128, compress_ratios: [1, 1, 1, 1] };
    expect(each(v4, 1, true)).toBe(each(v4, 1));
  });

  it('no room when the weights leave none', () => {
    const c = cardRoom(model, { perGpuBytes: 84e9, mlaAbsorbedBytes: none }, h100, { tp: 1, elem: 2 });
    expect(c.room).toBeUndefined();
    expect(c.least).toBe(0);
    expect(c.weights).toBe(84e9);
  });

  it('what a format may add after loading, and what MLA rebuilds, count for the worst case', () => {
    const plain = cardRoom(model, { perGpuBytes: 10e9, mlaAbsorbedBytes: none }, h100, { tp: 1, elem: 2 });
    const heavier = cardRoom({ ...model, formatGapShare: 0.1, formatGapFixedMiB: 100 }, { perGpuBytes: 10e9, mlaAbsorbedBytes: none }, h100, { tp: 1, elem: 2 });
    expect(heavier.room).toEqual(plain.room);
    expect(plain.least - heavier.least).toBeCloseTo(1e9 + 100 * MIB, -2);
    const rebuilt = cardRoom(model, { perGpuBytes: 10e9, mlaAbsorbedBytes: { min: 0, max: 2e9 } }, h100, { tp: 1, elem: 2 });
    expect(rebuilt.weights).toBe(11e9);
    expect((plain.room?.total ?? 0) - (rebuilt.room?.total ?? 0)).toBeCloseTo(1e9, -2);
    expect(plain.least - rebuilt.least).toBeCloseTo(2e9, -2);
  });

  it('the largest step decides what is kept: experts add their inner values, larger steps need more', () => {
    const kept = (f: ModelFactsEx, batchedTokens = 8192) => cardRoom({ ...model, facts: f }, { perGpuBytes: 10e9, mlaAbsorbedBytes: none }, h100, { tp: 1, elem: 2, limits: { batchedTokens, maxSeqs: 1024 } }).kept;
    const experts = { ...facts, feedForwardLength: 1, expertCount: 128, expertUsedCount: 16, expertFeedForwardLength: 8192 };
    expect(kept(experts)).toBeGreaterThan(kept(facts) + 1024 * MIB);
    expect(kept(facts, 32768)).toBeGreaterThan(kept(facts));
  });

  it('what config.json leaves out is assumed: layers from the cache, a feed-forward of four times the states of 4,096', () => {
    const kept = (f: ModelFactsEx) => cardRoom({ ...model, facts: f }, { perGpuBytes: 10e9, mlaAbsorbedBytes: none }, h100, { tp: 1, elem: 2 }).kept;
    const { blockCount: _, ...noLayers } = facts;
    expect(kept(noLayers)).toBe(kept(facts));
    const { feedForwardLength: __, ...noInner } = facts;
    expect(kept(noInner)).toBe(kept({ ...facts, feedForwardLength: 4 * 4096 }));
    expect(kept({ blockCount: 36 })).toBeGreaterThan(0);
  });
});
