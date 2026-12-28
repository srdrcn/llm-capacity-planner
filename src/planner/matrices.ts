/**
 * The matrices a token is multiplied by, as the engine runs them: Q, K and V in one call, the gate and up projections
 * in one call, each with the way tensor parallelism splits it. Read from the names and shapes of the checkpoint's own
 * tensors, so a new model needs no entry anywhere.
 */
import { passesOf, tensorRole, type LoadShape, type TensorInfo } from '../model/weights-exact';

export type MatrixFormat = 'bf16' | 'fp8' | 'nvfp4' | 'mxfp4' | 'int4';

export interface Matrix {
  /** What tensor parallelism splits: the output (column parallel), the input (row parallel) or nothing. */
  split: 'out' | 'in' | 'none';
  out: number;
  in: number;
  format: MatrixFormat;
  /** Calls of this shape in a step, all layers together. */
  count: number;
  /** Part of the attention: a measured attention module already holds it. */
  attention: boolean;
}

export interface Matrices {
  layers: Matrix[];
  /** The LM head: vocabulary × hidden. */
  head?: { out: number; in: number };
  /** Routed experts, always run together by one kernel. */
  experts?: { layers: number; count: number; perToken: number; hidden: number; inner: number; format: MatrixFormat };
}

/** Looked up or added, not multiplied. */
const SKIP_RE = /embed_tokens|wte|word_embeddings|tok_embeddings|ngram|engram|scale|zero|bias|_shape$/;
const EMBED_RE = /(^|\.)(embed_tokens|wte|word_embeddings|tok_embeddings|embed)\.weight$/;
const ROW_RE = /^(o_proj|down_proj|w2|dense|dense_4h_to_h|c_proj|out_proj|wo)$/;
const WHOLE_RE = /(gate|router|(^|_|w)(q|kv)_a(_proj)?(_with_mqa)?)$/;
const EXPERT_RE = /\.experts\./;
/** The layer of a tensor: everything up to the first number of its name ("model.layers.3"). */
const LAYER_RE = /^.*?\.\d+(?=\.)/;

function formatOf(t: TensorInfo, mx: ReadonlySet<string>): MatrixFormat {
  if (t.dtype === 'F8_E4M3' || t.dtype === 'F8_E5M2') return 'fp8';
  // gpt-oss keeps its MXFP4 in "blocks" beside whole-byte exponents.
  const shared = mx.has(t.name) || /blocks$/.test(t.name);
  if (t.dtype === 'I8') return shared ? 'mxfp4' : 'fp8';
  if (t.dtype === 'U8') return shared ? 'mxfp4' : 'nvfp4';
  return t.dtype === 'I32' ? 'int4' : 'bf16';
}

/** Values held by one stored element along the last dimension of a packed format. */
const packed = (t: TensorInfo, format: MatrixFormat) => (format === 'int4' ? 8 : format === 'mxfp4' || format === 'nvfp4' ? 2 : 1);

export interface MatrixModel {
  hidden: number;
  /** Words of the vocabulary. */
  vocab?: number;
  /** Experts of a layer and how many a token uses, as config.json gives them (0 without experts). */
  experts: number;
  perToken: number;
}

/** The matrices of a checkpoint. */
export function matricesOf(tensors: readonly TensorInfo[], shape: LoadShape, model: MatrixModel): Matrices {
  // Shared-exponent formats (MXFP4, MXFP8) keep an E8M0 scale beside the weight, some of them written as whole bytes (Kimi K3).
  const mx = new Set(tensors.flatMap((t) => (t.dtype === 'F8_E8M0' || (t.dtype === 'U8' && /scales?$/.test(t.name)) ? [t.name.replace(/\.(weight_)?scales?$/, '.weight'), t.name.replace(/\.weight_scale$/, '.weight_packed'), t.name.replace(/scales$/, 'blocks')] : [])));
  const calls = new Map<string, Matrix>();
  /** Layers with experts, and how often a token passes through each. */
  const expertLayers = new Map<string, number>();
  let expertParams = 0;
  let expertFormat: MatrixFormat = 'bf16';
  let head: Matrices['head'];
  let embedding: Matrices['head'];
  for (const t of tensors) {
    const role = tensorRole(t.name, shape);
    if (role === 'mtp' || role === 'vision') continue;
    const [first = 1, last = 1] = [t.shape[0], t.shape.at(-1)];
    const layer = LAYER_RE.exec(t.name)?.[0];
    const passes = layer === undefined ? 1 : passesOf(shape.loop, Number(layer.slice(layer.lastIndexOf('.') + 1)));
    if (EMBED_RE.test(t.name)) embedding = { out: first, in: last };
    if (EMBED_RE.test(t.name) || SKIP_RE.test(t.name) || t.dtype === 'I64') continue;
    const fused = model.experts > 0 && t.shape.length === 3 && first === model.experts;
    if ((EXPERT_RE.test(t.name) || fused) && !/shared_expert/.test(t.name)) {
      const f = formatOf(t, mx);
      expertParams += t.shape.length < 2 ? 0 : t.shape.reduce((a, b) => a * b, 1) * packed(t, f);
      if (f !== 'bf16') expertFormat = f;
      expertLayers.set(layer ?? '', passes);
      continue;
    }
    if (t.shape.length !== 2) continue;
    const format = formatOf(t, mx);
    const base = t.name.replace(/\.(weight|weight_packed|qweight|blocks)$/, '');
    const name = base.slice(base.lastIndexOf('.') + 1);
    const columns = last * packed(t, format);
    if (role === 'vocab' || (first === model.vocab && layer === undefined)) {
      head = { out: first, in: columns };
      continue;
    }
    const kind = /^([qkv]_proj|w[qkv]|query|key|value)$/.test(name) ? 'qkv' : /^(gate|up)_proj$|^w[13]$/.test(name) ? 'gate_up' : name;
    const key = `${base.slice(0, base.length - name.length)}${kind}`;
    const known = calls.get(key);
    if (known) known.out += first;
    else calls.set(key, { split: ROW_RE.test(name) ? 'in' : WHOLE_RE.test(name) ? 'none' : 'out', out: first, in: columns, format, attention: /attn|attention|mixer/.test(t.name), count: passes });
  }
  const merged = new Map<string, Matrix>();
  for (const { count, ...m } of calls.values()) {
    const key = JSON.stringify(m);
    const same = merged.get(key);
    if (same) same.count += count;
    else merged.set(key, { ...m, count });
  }
  head ??= shape.tiedEmbeddings ? embedding : undefined;
  return {
    layers: [...merged.values()],
    ...(head ? { head } : {}),
    ...(expertLayers.size > 0 && model.perToken > 0
      ? { experts: { layers: [...expertLayers.values()].reduce((a, n) => a + n, 0), count: model.experts, perToken: model.perToken, hidden: model.hidden, inner: expertParams / expertLayers.size / model.experts / (3 * model.hidden), format: expertFormat } }
      : {}),
  };
}
