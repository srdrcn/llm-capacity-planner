import { open } from 'node:fs/promises';
import { AppError } from '../contract/errors';
import { groupLayers, round3, type LayerShape } from './layers';
import type { AttentionGroup, KvLayout, ModelFactsEx } from './types';
import { passesOf, type LoadShape } from './weights-exact';

type Json = Record<string, unknown>;

function obj(v: unknown): Json | undefined {
  return v !== null && typeof v === 'object' && !Array.isArray(v) ? (v as Json) : undefined;
}
function num(v: unknown): number | undefined {
  return typeof v === 'number' && Number.isFinite(v) ? v : undefined;
}
function str(v: unknown): string | undefined {
  return typeof v === 'string' && v.length > 0 ? v : undefined;
}

const DTYPES: Record<string, { label: string; bytes: number }> = {
  float32: { label: 'F32', bytes: 4 },
  float16: { label: 'F16', bytes: 2 },
  bfloat16: { label: 'BF16', bytes: 2 },
};

/** Quant label of a transformers checkpoint: quantization method, else the weights dtype. */
export function quantFromHfConfig(c: Json): string | undefined {
  const q = obj(c.quantization_config);
  const method = str(q?.quant_method)?.toLowerCase();
  if (q && method) {
    const bits = num(q.bits) ?? num(q.w_bit) ?? 4;
    if (method === 'awq' || method === 'gptq') return `${method.toUpperCase()}-${bits}bit`;
    if (method === 'bitsandbytes') return q.load_in_4bit === true ? 'BNB-4bit' : 'BNB-8bit';
    return method.toUpperCase();
  }
  return DTYPES[str(c.torch_dtype) ?? str(c.dtype) ?? '']?.label;
}

type LayerKind = 'full' | 'sliding' | 'recurrent' | 'none';

const LAYER_TYPE_KIND: Record<string, LayerKind> = {
  full_attention: 'full',
  attention: 'full',
  sliding_attention: 'sliding',
  chunked_attention: 'sliding',
  linear_attention: 'recurrent',
  mamba: 'recurrent',
  conv: 'recurrent',
  mlp: 'none',
  moe: 'none',
};

/** Nemotron-H writes the stack as letters: Mamba, attention, feed-forward, experts. */
const HYBRID_KIND: Record<string, LayerKind> = { '*': 'full', M: 'recurrent', '-': 'none', E: 'none' };

const list = (v: unknown): unknown[] | undefined => (Array.isArray(v) ? v : undefined);

/** Key and value heads, by the names vLLM knows for them. */
const kvHeadsOf = (c: Json): number | undefined => num(c.num_key_value_heads) ?? num(c.num_attention_groups) ?? num(c.multi_query_group_num) ?? num(c.num_kv_heads) ?? num(c.n_head_kv);

/** Layers of the stack: stated, or counted where the kind of each is listed. */
const layerCount = (c: Json): number | undefined => num(c.num_hidden_layers) ?? num(c.n_layer) ?? num(c.num_layers) ?? list(c.layers_block_type)?.length;

/**
 * Whether a layer keeps a state instead of tokens, where config.json does not name the kind of each: Kimi lists its
 * full-attention layers, counted from 1; Ling ends every group of layers with one, and the stack with what is left over.
 */
function statefulLayers(c: Json, n: number): ((i: number) => boolean) | undefined {
  const full = list(obj(c.linear_attn_config)?.full_attn_layers);
  if (full) return (i) => !full.includes(i + 1);
  const group = num(c.layer_group_size);
  return group ? (i) => (i + 1) % group !== 0 && i < n - (n % group) : undefined;
}

/** The part of the stack that is gone through several times: Inkling 2 gives its bounds, GLM-5.4 the layers before it and its own. */
function loopOf(c: Json): LoadShape['loop'] {
  const core = obj(c.loop_config);
  const from = num(core?.core_start) ?? num(c.loop_prelude_layers) ?? 0;
  const to = num(core?.core_end) ?? from + (num(c.loop_layers) ?? 0);
  const passes = num(core?.num_passes) ?? num(c.loop_cycles) ?? 1;
  return to > from && passes > 1 ? { from, to, passes } : undefined;
}

/** The first setting with such a name that is a number, or a list of them, one for each layer (Hunyuan, Ernie). */
const named = (c: Json, name: RegExp): number | undefined =>
  Object.keys(c)
    .filter((key) => name.test(key))
    .map((key) => num(c[key]) ?? num(list(c[key])?.[0]))
    .find((n) => n !== undefined);

const EXPERTS = /^(num|n|moe_num)_((local|routed)_)?experts$/;
const EXPERTS_A_TOKEN = [/^((num|n|moe)_)*experts?_per_tok(en)?$/, /^(moe_top_?k|top_?k_experts|moe_k)$/, /^top_?k$/];

/**
 * Experts of a layer, how many of them a token uses, and their inner size, by the pattern of their names: every lab has its
 * own, and a speculative head's are not meant. NVIDIA's "puzzle" models give each layer its own numbers: their mean.
 */
function expertsOf(c: Json): { count?: number; used?: number; inner?: number } {
  const layers = (list(c.block_configs) ?? []).map(obj).filter((b): b is Json => b !== undefined && named(b, EXPERTS) !== undefined);
  const read = (...names: RegExp[]): number | undefined => {
    const all = (layers.length > 0 ? layers : [c]).flatMap((of) => names.map((name) => named(of, name)).find((n) => n !== undefined) ?? []);
    return all.length > 0 ? Math.round(all.reduce((a, n) => a + n, 0) / all.length) : undefined;
  };
  const out: ReturnType<typeof expertsOf> = {};
  const [count, used, inner] = [read(EXPERTS), read(...EXPERTS_A_TOKEN), read(/^(moe|expert)_intermediate_size$/)];
  if (count !== undefined) out.count = count;
  if (count && used !== undefined) out.used = used;
  if (inner !== undefined) out.inner = inner;
  return out;
}

/** Per-layer kind from the many ways transformers configs describe hybrid / SWA stacks. */
function layerKinds(c: Json, n: number, window: number | undefined): LayerKind[] {
  const types = list(c.layer_types) ?? list(c.layers_block_type);
  const hybrid = str(c.hybrid_override_pattern);
  const period = num(c.attn_layer_period);
  const interval = num(c.full_attention_interval);
  const swaPattern = num(c.sliding_window_pattern);
  const local = list(c.local_layer_ids);
  const stateful = statefulLayers(c, n);
  const out: LayerKind[] = [];
  for (let i = 0; i < n; i++) {
    let kind: LayerKind = 'full';
    if (types) kind = LAYER_TYPE_KIND[String(types[i])] ?? 'full';
    else if (hybrid) kind = HYBRID_KIND[hybrid[i] ?? '*'] ?? 'full';
    else if (period) kind = i % period === (num(c.attn_layer_offset) ?? 0) ? 'full' : 'recurrent';
    else if (interval) kind = (i + 1) % interval === 0 ? 'full' : 'recurrent';
    else if (stateful) kind = stateful(i) ? 'recurrent' : 'full';
    else if (window && swaPattern) kind = i % swaPattern < swaPattern - 1 ? 'sliding' : 'full';
    else if (local) kind = local.includes(i) ? 'sliding' : 'full';
    out.push(kind);
  }
  return out;
}

/**
 * Recurrent state elements per layer per sequence (Mamba / Mamba2 or gated linear attention): the
 * convolution state ((kernel − 1) × conv channels) and the SSM / delta-rule state, with its bytes per value where
 * they are the same whatever the model's.
 */
function recurrentState(c: Json, hidden: number): { conv: number; ssm: number; ssmBytes?: number } {
  // Kimi Delta Attention (Kimi K3, GLM-5.3-Flash, Ling 3): Q, K and V each pass a short convolution, and the state is FP32.
  // Ling 2.5's linear attention has the state alone.
  const delta = obj(c.linear_attn_config);
  const heads = num(delta?.num_heads) ?? (num(c.layer_group_size) ? num(c.num_attention_heads) : undefined);
  if (heads) {
    const dim = num(delta?.head_dim) ?? num(c.head_dim) ?? Math.floor(hidden / heads);
    const kernel = num(delta?.short_conv_kernel_size) ?? num(c.short_conv_kernel_size);
    return { ssm: heads * dim * dim, conv: kernel ? (kernel - 1) * 3 * heads * dim : 0, ...(kernel ? { ssmBytes: 4 } : {}) };
  }
  const nv = num(c.linear_num_value_heads);
  if (nv) {
    const dk = num(c.linear_key_head_dim) ?? 128;
    const dv = num(c.linear_value_head_dim) ?? 128;
    const nk = num(c.linear_num_key_heads) ?? nv;
    const conv = num(c.linear_conv_kernel_dim) ?? 4;
    return { ssm: nv * dk * dv, conv: (conv - 1) * (2 * nk * dk + nv * dv) };
  }
  const dState = num(c.state_size) ?? num(c.mamba_d_state) ?? num(c.ssm_state_size) ?? 128;
  const dConv = num(c.conv_kernel) ?? num(c.mamba_d_conv) ?? 4;
  const dInner = num(c.mamba_d_inner) ?? (num(c.mamba_expand) ?? num(c.expand) ?? 2) * hidden;
  const groups = num(c.mamba_n_groups) ?? num(c.n_groups) ?? 1;
  return { ssm: dInner * dState, conv: (dConv - 1) * (dInner + 2 * groups * dState) };
}

const flagged = (v: unknown, i: number): boolean | undefined => (Array.isArray(v) ? v.includes(i) : undefined);

/** Bytes vLLM's fp8_ds_mla layout gives an entry of `size` values: 656 for 576, 584 for 512 (scales, position values in BF16). */
const fp8Entry = (size: number) => size + 64 + (size > 512 ? 16 : 8);
/** The search key of DeepSeek's sparse attention, one for `each` tokens: always FP8, with an FP32 scale for 128 values. */
const dsaKey = (size: number, each: number): NonNullable<AttentionGroup['index']> => ({ heads: 1, size: size / each, bytes: (size + size / 32) / each });

/**
 * Compressed attention (DeepSeek V4): compress_ratios says for each layer how many tokens one cached entry stands for (0:
 * none are kept). Every layer also keeps the last `sliding_window` tokens plain, and a layer that compresses keeps the
 * FP32 sums of the group it is filling (two overlapping groups where it searches). V4.1 shares one layer's entries among
 * several (kv_source_layer_ids) and names the layers with a search key of their own (index_source_layer_ids).
 */
function compressedKv(c: Json, ratios: number[], size: number): KvLayout {
  const one = (g: Omit<LayerShape, 'attn' | 'recurrent' | 'kvHeads' | 'v'>): LayerShape => ({ attn: true, recurrent: false, kvHeads: 1, v: 0, ...(g.k > 0 && !g.bytes ? { fp8: fp8Entry(g.k) } : {}), ...g });
  const searched = Math.min(...ratios.filter((r) => r > 1));
  const shapes = ratios.flatMap((ratio, i) => {
    const out = [one({ k: size, window: num(c.sliding_window) ?? 128 })];
    if (ratio < 1) return out;
    const index = (flagged(c.index_source_layer_ids, i) ?? ratio === searched) ? { index: dsaKey(num(c.index_head_dim) ?? 0, ratio) } : {};
    const source = flagged(c.kv_source_layer_ids, i);
    if (source !== false) out.push(one({ k: size, every: ratio, ...index }));
    else if ('index' in index) out.push(one({ k: 0, ...index }));
    if (source === undefined && ratio > 1) {
      const groups = ratio === searched ? 2 : 1;
      out.push(one({ k: 2 * size * groups, window: ratio * groups, bytes: 2 * size * groups * 4 }));
    }
    return out;
  });
  return { groups: groupLayers(shapes), recurrentLayers: 0, recurrentBytesPerSeq: 0, latent: true };
}

/** The search key a sparse-attention layer caches beside each token: DeepSeek's DSA, Qwen4's and MiniMax M3's. */
function searchKey(c: Json, i: number): LayerShape['index'] {
  const types = Array.isArray(c.indexer_types) ? c.indexer_types : undefined;
  const dsa = num(c.index_head_dim);
  // A "shared" layer searches with the result of the one before it.
  if (dsa) return types && types[i] !== 'full' ? undefined : dsaKey(dsa, c.index_kpool_compress === true ? (num(c.index_kpool) ?? 1) : 1);
  const qsa = num(c.indexer_head_dim);
  if (qsa) return { heads: num(c.indexer_kv_heads) ?? 1, size: qsa / (num(c.indexer_compress_ratio) ?? 1) };
  const msa = obj(c.sparse_attention_config);
  const size = num(msa?.sparse_index_dim);
  if (!size || msa?.use_sparse_attention === false || (Array.isArray(msa?.sparse_attention_freq) && msa.sparse_attention_freq[i] === 0)) return undefined;
  return { heads: num(msa?.sparse_num_index_heads) ?? 1, size };
}

/**
 * What Inkling's short convolutions keep: the last `sconv_kernel_size` keys, values and outputs of a layer's attention and
 * feed-forward, in rows as wide as a power of two, always BF16. Its second generation keeps the outputs whole on every card.
 */
function shortConv(c: Json, hidden: number, heads: number, size: number): LayerShape | undefined {
  const kernel = num(c.sconv_kernel_size);
  if (!kernel || c.use_sconv === false) return undefined;
  const row = 2 * 2 ** Math.ceil(Math.log2(2 * size + (2 * hidden) / heads));
  const whole = num(c.n_layers_per_attn_res_block) !== undefined;
  return { attn: true, recurrent: false, k: 0, v: 0, window: kernel, block: kernel, kvHeads: whole ? 1 : heads, bytes: whole ? heads * row : row };
}

/** Rows of its own a request of a hybrid model takes: a ring where search keys are summed up a few at a time, the word table's state. */
function ownRows(c: Json): NonNullable<KvLayout['own']> {
  const together = num(c.indexer_compress_ratio) ?? (c.index_kpool_compress === true ? num(c.index_kpool) : undefined) ?? 1;
  return { rings: together > 1 ? 1 : 0, states: list(c.ple_layer_ids)?.length ? 1 : 0 };
}

const DTYPE_SIZE: Record<string, number> = { float32: 4, float16: 2, bfloat16: 2 };

export interface HfConfigFactsOptions {
  name?: string;
  parameterCount?: number;
  fileBytes?: number;
}

/** The chat template of a checkpoint: tokenizer_config.json's chat_template (a string, or named templates), else chat_template.jinja. */
export function chatTemplateOf(tokenizerConfig: unknown, jinja?: string): string | undefined {
  const t = obj(tokenizerConfig)?.chat_template;
  if (typeof t === 'string') return t;
  if (Array.isArray(t)) return t.map((x) => str(obj(x)?.template) ?? '').join('\n');
  return jinja;
}

/**
 * The language part of a multimodal checkpoint's config.json (Gemma, Qwen-VL and Llava keep it in text_config, Nemotron-VL
 * and InternVL in llm_config, others in language_config, Qwen-Omni one level down). Undefined when the settings are at the top.
 */
export function textConfigOf(raw: unknown): Record<string, unknown> | undefined {
  const top = obj(raw);
  return obj(top?.text_config) ?? obj(top?.llm_config) ?? obj(top?.language_config) ?? obj(obj(top?.thinker_config)?.text_config);
}

/** Facts for a safetensors checkpoint from its config.json (vLLM path). */
export function factsFromHfConfig(raw: unknown, opts: HfConfigFactsOptions = {}): ModelFactsEx {
  const top = obj(raw) ?? {};
  const c: Json = { ...top, ...textConfigOf(top) };
  const facts: ModelFactsEx = {};
  const set = <K extends keyof ModelFactsEx>(k: K, v: ModelFactsEx[K] | undefined) => {
    if (v !== undefined) facts[k] = v;
  };
  const archs = Array.isArray(top.architectures) ? top.architectures : [];
  set('architecture', str(archs[0]) ?? str(c.model_type));
  // A vision part of its own (vision_config, or the vision tower's settings): it reads images.
  if (obj(top.vision_config) || obj(top.vision_tower_config)) set('vision', true);
  set('name', opts.name);
  if (opts.parameterCount) set('paramsB', round3(opts.parameterCount / 1e9));
  set('quant', quantFromHfConfig(c));
  if (opts.parameterCount && opts.fileBytes) set('bitsPerWeight', Math.round(((opts.fileBytes * 8) / opts.parameterCount) * 100) / 100);

  const hidden = num(c.hidden_size) ?? num(c.n_embd) ?? num(c.d_model);
  const heads = num(c.num_attention_heads) ?? num(c.n_head);
  const layers = layerCount(c);
  const kvHeadsRaw = kvHeadsOf(c) ?? heads;
  const headDim = num(c.head_dim) ?? (hidden && heads ? Math.floor(hidden / heads) : undefined);
  set('embeddingLength', hidden);
  set('headCount', heads);
  set('blockCount', layers);
  set('contextLength', num(c.max_position_embeddings) ?? num(c.n_positions) ?? num(c.seq_length) ?? num(c.model_max_length));
  const experts = expertsOf(c);
  set('expertCount', experts.count);
  set('expertUsedCount', experts.used);
  set('vocabSize', num(c.vocab_size));
  set('feedForwardLength', num(c.intermediate_size));
  set('expertFeedForwardLength', experts.inner);
  const vision = obj(top.vision_config);
  const visionHidden = num(vision?.hidden_size) ?? num(vision?.embed_dim);
  const visionLayers = num(vision?.num_hidden_layers) ?? num(vision?.depth);
  if (visionHidden && visionLayers) set('visionEncoder', { hiddenSize: visionHidden, layers: visionLayers });

  // MLA (DeepSeek, Kimi): vLLM caches one latent vector of kv_lora_rank + rope dims per token.
  const lora = num(c.kv_lora_rank);
  const kvHeads = lora ? 1 : kvHeadsRaw;
  const keyLength = lora ? lora + (num(c.qk_rope_head_dim) ?? 64) : headDim;
  const valueLength = lora ? 0 : headDim;
  set('headCountKv', kvHeads);
  set('keyLength', keyLength);
  set('valueLength', valueLength);
  // Gemma 4: the full-attention (global) layers have their own KV heads and head size.
  const globalKvHeads = lora ? undefined : num(c.num_global_key_value_heads);
  const globalHeadDim = lora ? undefined : num(c.global_head_dim);
  // Inkling: the layers with a window have theirs.
  const localKvHeads = num(c.swa_num_key_value_heads);
  const localHeadDim = num(c.swa_head_dim);

  if (layers) {
    const window = c.use_sliding_window === false ? undefined : (num(c.sliding_window) ?? num(c.sliding_window_size) ?? num(c.attention_chunk_size));
    const kinds = layerKinds(c, layers, window);
    const loop = loopOf(c);
    const conv = shortConv(c, hidden ?? 4096, kvHeads ?? 8, keyLength ?? 128);
    // Every pass through a layer keeps keys and values of its own.
    const shapes = kinds.flatMap((kind, i): LayerShape[] => {
      const index = kind === 'full' ? searchKey(c, i) : undefined;
      const [ownHeads, ownDim] = kind === 'full' ? [globalKvHeads, globalHeadDim] : [localKvHeads, localHeadDim];
      const layer: LayerShape = {
        attn: kind === 'full' || kind === 'sliding',
        kvHeads: ownHeads ?? kvHeads ?? 8,
        k: ownDim ?? keyLength ?? 128,
        v: ownDim ?? valueLength ?? 128,
        ...(kind === 'sliding' && window ? { window } : {}),
        ...(index ? { index } : {}),
        ...(lora && kind === 'full' && num(c.index_head_dim) ? { sparse: true, fp8: fp8Entry(keyLength as number) } : {}),
        recurrent: kind === 'recurrent',
      };
      return Array.from({ length: passesOf(loop, i) }, () => (conv ? [layer, conv] : [layer])).flat();
    });
    const recurrentLayers = kinds.filter((k) => k === 'recurrent').length;
    const swaLayers = window ? kinds.filter((k) => k === 'sliding').length : 0;
    const attnLayers = kinds.filter((k) => k === 'full' || k === 'sliding').length;
    const state = recurrentState(c, hidden ?? 4096);
    // vLLM keeps the convolution state in the model dtype and the SSM state in mamba_ssm_dtype when the config sets it.
    const modelBytes = DTYPE_SIZE[str(c.torch_dtype) ?? str(c.dtype) ?? ''] ?? 2;
    const ssmBytes = state.ssmBytes ?? DTYPE_SIZE[str(c.mamba_ssm_dtype) ?? str(c.mamba_ssm_cache_dtype) ?? ''] ?? modelBytes;
    facts.kv = Array.isArray(c.compress_ratios)
      ? compressedKv(c, c.compress_ratios.slice(0, layers).map(Number), keyLength ?? 512)
      : {
          groups: groupLayers(shapes),
          recurrentLayers,
          recurrentBytesPerSeq: recurrentLayers > 0 ? recurrentLayers * (state.conv + state.ssm) * 4 : 0,
          ...(recurrentLayers > 0 ? { recurrentState: { convElems: state.conv, ssmElems: state.ssm, convBytes: modelBytes, ssmBytes } } : {}),
          ...(lora ? { latent: true } : {}),
          ...(recurrentLayers > 0 && shapes.some((s) => s.index) ? { own: ownRows(c) } : {}),
        };
    if (swaLayers > 0) {
      set('slidingWindow', window);
      set('slidingWindowLayers', swaLayers);
    }
    set('fullAttentionLayers', attnLayers - swaLayers);
  }
  return facts;
}

/**
 * RoPE caches vLLM builds (one per distinct rotary embedding): YaRN covers original × factor positions,
 * the others max_position_embeddings; the rotary dims are the rope head size (MLA) or head_dim ×
 * partial_rotary_factor. Gemma's local (sliding) layers have a RoPE of their own.
 */
function ropeCaches(c: Json, heads: number | undefined): LoadShape['rope'] {
  const hidden = num(c.hidden_size);
  const headDim = num(c.head_dim) ?? (hidden && heads ? Math.floor(hidden / heads) : undefined);
  const maxPos = num(c.max_position_embeddings);
  if (!headDim || !maxPos) return [];
  const scaling = obj(c.rope_scaling);
  const yarn = scaling && str(scaling.rope_type ?? scaling.type) === 'yarn' ? (num(scaling.original_max_position_embeddings) ?? 0) * (num(scaling.factor) ?? 1) : 0;
  const positions = Math.max(maxPos, yarn);
  const params = obj(c.rope_parameters);
  const full = obj(params?.full_attention);
  const partial = num(full?.partial_rotary_factor) ?? num(c.partial_rotary_factor) ?? 1;
  const out: LoadShape['rope'] = [{ positions, rotaryDim: num(c.qk_rope_head_dim) ?? Math.floor((num(c.global_head_dim) ?? headDim) * partial) }];
  if (num(c.rope_local_base_freq) !== undefined || obj(params?.sliding_attention)) out.push({ positions, rotaryDim: headDim });
  return out;
}

/** What vLLM's loading rules need from config.json (weights-exact.ts). */
export function loadShapeFromHfConfig(raw: unknown): LoadShape {
  const top = obj(raw) ?? {};
  const c: Json = { ...top, ...textConfigOf(top) };
  const heads = num(c.num_attention_heads) ?? num(c.n_head);
  const lora = num(c.kv_lora_rank);
  const shape: LoadShape = {
    layers: layerCount(c) ?? 0,
    mtpLayers: num(c.num_nextn_predict_layers) ?? 0,
    // transformers' default is tied embeddings; most configs say it explicitly.
    tiedEmbeddings: (c.tie_word_embeddings ?? top.tie_word_embeddings) !== false,
    rope: ropeCaches(c, heads),
  };
  const loop = loopOf(c);
  if (loop) shape.loop = loop;
  if (heads) shape.heads = heads;
  const kv = kvHeadsOf(c) ?? heads;
  if (kv) shape.kvHeads = kv;
  if (lora) shape.mla = { kvLoraRank: lora, qkNope: num(c.qk_nope_head_dim) ?? 128, vHead: num(c.v_head_dim) ?? 128 };
  return shape;
}

const MAX_SAFETENSORS_HEADER = 100 * 1024 * 1024;

/** Exact parameter count from safetensors headers (8-byte LE length + JSON with tensor shapes). */
export async function safetensorsParamCount(files: string[]): Promise<number> {
  let total = 0;
  for (const f of files) {
    const fh = await open(f, 'r');
    try {
      const lenBuf = Buffer.alloc(8);
      await fh.read(lenBuf, 0, 8, 0);
      const len = Number(lenBuf.readBigUInt64LE(0));
      if (len <= 1 || len > MAX_SAFETENSORS_HEADER) throw new AppError('MODEL_INVALID', `Bad safetensors header in ${f}`);
      const buf = Buffer.alloc(len);
      await fh.read(buf, 0, len, 8);
      const header = JSON.parse(buf.toString('utf8')) as Record<string, { shape?: number[] }>;
      for (const [name, t] of Object.entries(header)) {
        if (name === '__metadata__') continue;
        total += (t.shape ?? []).reduce((a, b) => a * b, 1);
      }
    } finally {
      await fh.close();
    }
  }
  return total;
}
