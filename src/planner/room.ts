/**
 * The memory vLLM leaves for conversations on each card (its KV cache). Since vLLM 0.34 nothing has to be set for it: the
 * engine loads the weights, runs its largest step, and gives the cache whatever the card has left, less what that step
 * needed and three quarters of it once more, 1 GiB at least (v1/worker/extensible_kv_cache.py). Compared with 25 start-ups
 * of vLLM 0.36 on five cards in test/planner/room.test.ts.
 */
import { schedulerDefaults, servingFixedCosts, vllmGraphSizes, type SchedulerLimits } from '../model/serving-fit';
import type { KvLayout, ModelFactsEx } from '../model/types';
import { tokenBytes, vllmKvPlan } from '../model/vllm-kv';
import type { WeightsPerGpu } from '../model/weights-exact';
import type { Room } from '../sizing/simulate';
import type { Gpu } from './hardware';

const MIB = 1024 * 1024;
/** Prompt probabilities are worked out this many tokens at a time, with the raw and the normalized scores side by side. */
const SCORED = 1024;
/** Steps whose tokens a sliding-window layer still holds: the one running and the one prepared beside it. */
const IN_FLIGHT = 2;
/**
 * DeepSeek's sparse attention sets memory aside for its search: the keys of 40 of the longest prompts, and the scores of
 * every request being written, 512 MiB at least (v1/attention/backends/mla/indexer.py, layers/sparse_attn_indexer.py).
 */
const SEARCHED = { prompts: 40, scoresMib: 512 };
/** The longest requests of a chat and of coding tools (sizing/load.ts). */
const LONGEST = { min: 40_000, max: 200_000 };

export interface RoomModel {
  /** Without the vision part when the engine does not load it. */
  facts: ModelFactsEx;
  layout: KvLayout;
  /** Bytes a weight format may add after loading (weights-verification.ts). */
  formatGapShare: number;
  formatGapFixedMiB?: number;
}

export interface CardRoom {
  /** Bytes for conversations on one card, and what one conversation takes there. Undefined when the weights leave none. */
  room?: Room;
  /** Of the same: with the largest needs of the engine and the smallest memory the card shows. */
  least: number;
  /** Bytes of each card: the weights, and what the engine keeps for its work. */
  weights: number;
  kept: number;
  limits: Pick<SchedulerLimits, 'batchedTokens' | 'maxSeqs'>;
}

/** vLLM's own limits on the card: the A100 is held to the small ones, although it has the memory for more. */
export function limitsOn(gpu: Pick<Gpu, 'name' | 'totalMiB' | 'cudaMiB'>, tp: number): Pick<SchedulerLimits, 'batchedTokens' | 'maxSeqs'> {
  const { batchedTokens, maxSeqs } = schedulerDefaults('vllm', /a100/i.test(gpu.name) ? 0 : (gpu.totalMiB ?? gpu.cudaMiB.max), tp);
  return { batchedTokens, maxSeqs };
}

/**
 * FP8 as the kernels of Blackwell servers read it for DeepSeek's sparse attention: plain bytes, where the others want
 * scales and position values beside them (v1/attention/backends/mla/flashinfer_mla_sparse.py, flashmla_sparse.py).
 */
const plain = (layout: KvLayout): KvLayout => ({ ...layout, groups: layout.groups.map(({ fp8, ...g }) => (fp8 === undefined || g.sparse ? g : { ...g, fp8 })) });

/** What a conversation takes on one card: a part for every token it holds, and the state of recurrent layers. */
export function conversationOf(layout: KvLayout, elem: number, tp: number, keys?: number): Pick<Room, 'fixed' | 'groups'> {
  const groups: Room['groups'] = [];
  const add = (window: number | null, perToken: number) => {
    const same = groups.find((x) => x.window === window);
    if (same) same.perToken += perToken;
    else groups.push({ window, perToken });
  };
  const plan = layout.recurrentLayers > 0 ? vllmKvPlan(layout, { elem, tp, batchedTokens: 0, ...(keys === undefined ? {} : { keys }) }) : undefined;
  if (!plan) {
    for (const g of layout.groups) add(g.window ?? null, g.layers * tokenBytes(g, elem, tp, layout.latent, keys));
    return { fixed: 0, groups };
  }
  // Blocks are as large as a state here, hundreds or thousands of tokens: the last one of a conversation is half empty.
  let halves = 0;
  for (const b of plan.buckets) {
    if (b.kind === 'state') continue;
    add(b.window ?? null, (b.groups * plan.blockBytes) / b.blockTokens);
    halves += b.groups / 2;
  }
  return { fixed: plan.blockBytes * (plan.fixedBlocks + halves), groups };
}

export interface RoomOptions {
  tp: number;
  /** Bytes per value of the cache (CACHE_BYTES), and of the search keys beside it (2 when left out). */
  elem: number;
  keys?: number;
  /** The card is a Blackwell server's (compute capability 10). */
  server?: boolean;
  limits?: Pick<SchedulerLimits, 'batchedTokens' | 'maxSeqs'>;
}

/** `w`: the weights of the same split (weightsPerGpu), one for all cards. */
export function cardRoom(m: RoomModel, w: Pick<WeightsPerGpu, 'perGpuBytes' | 'mlaAbsorbedBytes'>, gpu: Pick<Gpu, 'name' | 'totalMiB' | 'cudaMiB'>, o: RoomOptions): CardRoom {
  const { facts } = m;
  const { tp, elem } = o;
  const limits = o.limits ?? limitsOn(gpu, tp);
  const layers = facts.blockCount ?? m.layout.groups.reduce((a, g) => a + g.layers, m.layout.recurrentLayers);
  const f = servingFixedCosts(facts, 'vllm', { tp, layers, limits: { ...limits, decodeGraphs: vllmGraphSizes(limits.maxSeqs, limits.batchedTokens), prefillGraphs: [] } });
  // The largest step: every token passes through the layers, then the words of a prompt are scored a slice at a time.
  const pass = (stepBytes(facts, tp) * limits.batchedTokens) / MIB;
  const scores = (2 * Math.min(SCORED, limits.batchedTokens) * (facts.vocabSize ?? 0) * 4) / MIB;
  const spare = (peak: number) => peak + Math.max(1024, 0.75 * peak);
  const search = searchMib(m, limits.maxSeqs);
  const step = { min: Math.max(pass, scores, f.vision.min) + search.min, max: Math.max(pass + scores, f.vision.max) + search.max };
  const kept = {
    min: f.cudaContext.min + f.workspaces.min + f.cudaGraphs.min + f.nccl.min + spare(step.min),
    max: f.cudaContext.max + f.workspaces.max + f.cudaGraphs.max + f.nccl.max + spare(step.max),
  };
  const weights = w.perGpuBytes + (w.mlaAbsorbedBytes.min + w.mlaAbsorbedBytes.max) / 2;
  // What a format was once seen to add after loading counts for the worst case only: vLLM 0.36 showed none of it.
  const most = w.perGpuBytes + w.mlaAbsorbedBytes.max + m.formatGapShare * w.perGpuBytes + (m.formatGapFixedMiB ?? 0) * MIB;
  const each = conversationOf(o.server && elem === 1 ? plain(m.layout) : m.layout, elem, tp, o.keys);
  const windows = each.groups.reduce((a, g) => a + (g.window ? g.perToken : 0), 0) * IN_FLIGHT * limits.batchedTokens;
  const total = ((gpu.cudaMiB.min + gpu.cudaMiB.max) / 2 - (kept.min + kept.max) / 2) * MIB - weights - windows;
  return {
    ...(total > 0 ? { room: { total, ...each } } : {}),
    least: Math.max(0, (gpu.cudaMiB.min - kept.max) * MIB - most - windows),
    weights,
    kept: ((kept.min + kept.max) / 2) * MIB,
    limits,
  };
}

/** Memory for the sparse search; none where the model has no such keys. */
function searchMib({ layout, facts }: RoomModel, maxSeqs: number): { min: number; max: number } {
  const key = Math.max(0, ...layout.groups.map((g) => g.index?.bytes ?? 0));
  const of = (longest: number) => {
    const tokens = Math.min(longest, facts.contextLength ?? longest);
    return key && (SEARCHED.prompts * tokens * key) / MIB + Math.max(SEARCHED.scoresMib, (maxSeqs * tokens * 4) / MIB);
  };
  return { min: of(LONGEST.min), max: of(LONGEST.max) };
}

/** Bytes a token of a step holds while it passes through a layer: its states, and the feed-forward's (an expert's) inner values. */
function stepBytes(facts: ModelFactsEx, tp: number): number {
  const h = facts.embeddingLength ?? 4096;
  const dense = 2 * (6 * h + (3 * (facts.feedForwardLength ?? 4 * h)) / tp);
  const [used, inner] = [facts.expertUsedCount, facts.expertFeedForwardLength];
  return used && inner ? Math.max(dense, 2 * (6 * h + used * ((3 * inner) / tp + h))) : dense;
}
