/**
 * vLLM v0.31's KV cache planner (v1/core/kv_cache_utils.py, kv_cache_interface.py), replicated:
 *  - every layer has a spec: full attention, sliding window, or a recurrent (Mamba / gated-delta) state;
 *  - pages are made uniform: the attention block (16 tokens) grows until one page holds a recurrent
 *    layer's state (rounded up to a multiple of 16 tokens), the smaller attention specs get larger
 *    blocks, and recurrent pages are padded to the attention page;
 *  - layers of the same spec form buckets, split into groups of `group_size` layers (the smallest
 *    bucket, or the largest when it is under 1.5× the smallest; short buckets padded); one block of
 *    the shared pool costs page × group_size;
 *  - a request needs, per group: full attention cdiv(len, block) blocks, sliding window
 *    cdiv(min(window − 1 + step tokens, len), block) + 1, a recurrent state 2 blocks with prefix
 *    caching ("align", the default) or 1;
 *  - start-up refuses a max_model_len whose one request needs more than the KV memory; the
 *    concurrency it prints is pool blocks ÷ blocks per request.
 * Checked on an RTX 5090 (Qwen3.8-27B-NVFP4, 16 attention + 48 gated-delta layers): the five
 * "X GiB KV cache is needed" errors and "Maximum concurrency … 10.00x" come out exactly.
 *
 * A hybrid model that searches among its stored tokens (Qwen4, GLM-5.3-Flash) is laid out differently since v0.34:
 * packedPlan.
 */
import type { AttentionGroup, KvLayout } from './types';

/** How conversations are stored (--kv-cache-dtype): the engine's usual BF16, FP8, or 4 bits with a scale for every 16 values. */
export type CacheFormat = 'bf16' | 'fp8' | 'nvfp4';
/** Bytes a value takes in each. */
export const CACHE_BYTES: Record<CacheFormat, number> = { bf16: 2, fp8: 1, nvfp4: 0.5625 };
/** Values of a latent that carry the position: FP8 even where the rest has 4 bits. */
const POSITION = 64;

/** KV head count on one GPU: tensor parallelism splits the heads, replicating them when there are fewer than GPUs. */
export function kvHeadsPerGpu(kvHeads: number, tp: number): number {
  return Math.max(1, Math.floor(kvHeads / tp));
}

/** Bytes one token takes in one layer of the group on one GPU, at `elem` bytes per value and `keys` per value of a search key. */
export function tokenBytes(g: AttentionGroup, elem: number, tp: number, latent = false, keys = 2): number {
  const heads = latent ? g.kvHeads : kvHeadsPerGpu(g.kvHeads, tp);
  if (g.bytes) return heads * g.bytes;
  const index = g.index ? kvHeadsPerGpu(g.index.heads, tp) * (g.index.bytes ?? g.index.size * keys) : 0;
  let entry = (g.keyLength + g.valueLength) * elem;
  if (g.fp8 && elem < 2) entry = elem < 1 ? (g.keyLength - POSITION) * elem + POSITION : g.fp8;
  return (heads * entry) / (g.every ?? 1) + index;
}

export const VLLM_BASE_BLOCK = 16;

export interface VllmKvOptions {
  /** Bytes per KV element (CACHE_BYTES). */
  elem: number;
  /** Bytes per value of the search keys; 2 when left out. */
  keys?: number;
  tp: number;
  /** max_num_batched_tokens: the sliding-window layers keep one step beyond the window. */
  batchedTokens: number;
  /** Prefix caching on (vLLM's default): a recurrent layer keeps 2 states per request. */
  prefixCaching?: boolean;
}

interface Bucket {
  kind: 'full' | 'window' | 'state';
  layers: number;
  /** Attention: bytes per token per layer on one GPU. */
  perToken: number;
  window?: number;
  /** Recurrent: one state per layer on one GPU. */
  stateBytes?: number;
  blockTokens: number;
}

export interface VllmKvPlan {
  pageBytes: number;
  groupSize: number;
  /** Bytes of one block of the pool (page × group size). */
  blockBytes: number;
  buckets: { kind: Bucket['kind']; layers: number; groups: number; blockTokens: number; window?: number }[];
  /** Pool blocks one request of `len` tokens takes. */
  blocksPerRequest: (len: number) => number;
  /** Bytes vLLM requires for one request of `len` tokens (its start-up check). */
  bytesPerRequest: (len: number) => number;
  /** Requests of `len` tokens a pool of `bytes` holds (vLLM's "Maximum concurrency"). */
  concurrency: (bytes: number, len: number) => number;
  /** Of those blocks, the ones a request takes whatever its length: states, rings. */
  fixedBlocks: number;
  /** Padding layers added to even out the groups. */
  paddingLayers: number;
}

const cdiv = (a: number, b: number) => Math.ceil(a / b);
const alignUp = (a: number, b: number) => cdiv(a, b) * b;

/** Tokens a block grows by until its page holds a state: vLLM's kernels for one shared latent (MLA) read 128 at a time. */
const blockStep = (layout: KvLayout) => (layout.latent ? 128 : VLLM_BASE_BLOCK);
/** A request holds the state it runs on and, with prefix caching, the one a next turn can start from. */
const stateBlocksOf = (opts: VllmKvOptions) => (opts.prefixCaching === false ? 1 : 2);

/**
 * One block is a row of pages: all layers that keep tokens, with their search keys. Rows of the same size are filled with
 * states, as many as fit. The block is sized so that a layer's page holds a state, counting whole bytes per value even for
 * a 4-bit cache. Checked on three cards against vLLM 0.36 (Qwen4-35B-A3B): 10 rows for a request of 4,096 tokens.
 */
function packedPlan(layout: KvLayout, stateBytes: number, opts: VllmKvOptions): VllmKvPlan {
  const page = (elem: number, keys: boolean) => layout.groups.map(({ index, ...g }) => ({ layers: g.layers, bytes: tokenBytes({ ...g, ...(keys && index ? { index } : {}) }, elem, opts.tp, layout.latent, opts.keys) }));
  const widest = Math.max(...page(Math.ceil(opts.elem), false).map((g) => g.bytes));
  const step = blockStep(layout);
  const blockTokens = step * cdiv(stateBytes, step * widest);
  const blockBytes = blockTokens * page(opts.elem, true).reduce((a, g) => a + g.layers * g.bytes, 0);
  const layers = layout.groups.reduce((a, g) => a + g.layers, 0);
  const groups = Math.max(cdiv(layout.recurrentLayers, layers), cdiv(layout.recurrentLayers, Math.max(1, Math.floor(blockBytes / (blockTokens * widest)))));
  const own = layout.own ?? { rings: 0, states: 0 };
  const fixedBlocks = own.rings + (groups + own.states) * stateBlocksOf(opts);
  const blocksPerRequest = (len: number) => cdiv(len, blockTokens) + fixedBlocks;
  return {
    pageBytes: blockTokens * widest,
    groupSize: layers,
    blockBytes,
    buckets: [
      { kind: 'full', layers, groups: 1, blockTokens },
      { kind: 'state', layers: layout.recurrentLayers, groups, blockTokens: 1 },
    ],
    blocksPerRequest,
    bytesPerRequest: (len) => blocksPerRequest(len) * blockBytes,
    concurrency: (bytes, len) => Math.floor(bytes / blockBytes) / blocksPerRequest(len),
    fixedBlocks,
    paddingLayers: 0,
  };
}

/** The plan of a model's KV cache on one GPU (module comment); undefined without any cached layer. */
export function vllmKvPlan(layout: KvLayout, opts: VllmKvOptions): VllmKvPlan | undefined {
  const buckets: Bucket[] = [];
  for (const g of layout.groups) {
    const perToken = tokenBytes(g, opts.elem, opts.tp, layout.latent, opts.keys);
    const kind = g.window ? 'window' : 'full';
    const same = buckets.find((b) => b.kind === kind && b.perToken === perToken && b.window === g.window);
    if (same) same.layers += g.layers;
    else buckets.push({ kind, layers: g.layers, perToken, blockTokens: g.block ?? VLLM_BASE_BLOCK, ...(g.window ? { window: g.window } : {}) });
  }
  const rs = layout.recurrentState;
  if (layout.recurrentLayers > 0 && rs) {
    const stateBytes = (rs.convElems * rs.convBytes + rs.ssmElems * rs.ssmBytes) / opts.tp;
    if (layout.groups.some((g) => g.index)) return packedPlan(layout, stateBytes, opts);
    buckets.push({ kind: 'state', layers: layout.recurrentLayers, perToken: 0, stateBytes, blockTokens: 1 });
  }
  if (buckets.length === 0) return undefined;

  // Uniform page: the widest attention spec sets it (its first block, or enough tokens to hold a state).
  const attention = buckets.filter((b) => b.kind !== 'state');
  const widest = Math.max(...attention.map((b) => b.perToken), 0);
  const state = Math.max(...buckets.map((b) => b.stateBytes ?? 0));
  let pageBytes: number;
  if (widest === 0) pageBytes = state;
  else if (state > 0) pageBytes = alignUp(cdiv(state, widest), blockStep(layout)) * widest;
  else pageBytes = Math.max(...attention.map((b) => b.blockTokens * b.perToken));
  for (const b of attention) b.blockTokens = pageBytes / b.perToken;

  const counts = buckets.map((b) => b.layers);
  const min = Math.min(...counts);
  const max = Math.max(...counts);
  const groupSize = max < min * 1.5 ? max : min;
  const plan = buckets.map((b) => ({ ...b, groups: cdiv(b.layers, groupSize) }));
  const paddingLayers = plan.reduce((a, b) => a + b.groups * groupSize - b.layers, 0);
  const blockBytes = pageBytes * groupSize;
  const stateBlocks = stateBlocksOf(opts);

  const blocksPerRequest = (len: number) =>
    plan.reduce((a, b) => {
      let blocks: number;
      if (b.kind === 'state') blocks = stateBlocks;
      else if (b.kind === 'window') blocks = cdiv(Math.min((b.window as number) - 1 + opts.batchedTokens, len), b.blockTokens) + 1;
      else blocks = cdiv(len, b.blockTokens);
      return a + b.groups * blocks;
    }, 0);
  return {
    pageBytes,
    groupSize,
    blockBytes,
    buckets: plan.map((b) => ({ kind: b.kind, layers: b.layers, groups: b.groups, blockTokens: b.blockTokens, ...(b.window ? { window: b.window } : {}) })),
    blocksPerRequest,
    bytesPerRequest: (len) => blocksPerRequest(len) * blockBytes,
    concurrency: (bytes, len) => Math.floor(bytes / blockBytes) / blocksPerRequest(len),
    fixedBlocks: plan.reduce((a, b) => a + (b.kind === 'state' ? b.groups * stateBlocks : 0), 0),
    paddingLayers,
  };
}
