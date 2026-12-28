/**
 * The step cost (sizing/step.ts) of a model on a card and a tensor-parallel split: the kernels its layers call, each at
 * the size this model gives it, added up. What depends on the load stays open; the rest is condensed to a few numbers.
 */
import type { Gpu } from '../planner/hardware';
import type { Matrices, MatrixFormat } from '../planner/matrices';
import type { KvLayout } from '../model/types';
import type { StepCost } from '../sizing/step';
import { expertTerms, KV_BYTES, linearTerms, MODULE_WINDOWS, writeTerms, type CardKernels, type ExpertShape, type KvFormat, type Module, type Rates, type WeightKernel } from './tables';

/** What the step cost needs to know of a model, beyond its matrices. */
export interface SpeedShape {
  /** Layers a token passes through, each as often as it does. */
  layers: number;
  hidden: number;
  heads: number;
  /** Inner size of the dense feed-forward (0 when every layer has experts). */
  inner: number;
  matrices: Matrices;
  kv: KvLayout;
  /** Architecture names of config.json, the text part's too. */
  architectures: string[];
  /** Layers by the tokens one cache entry stands for (DeepSeek V4's compress_ratios). */
  ratios?: Record<number, number>;
  /** Sparse attention: how many earlier entries a token reads, the ones its search key finds. */
  topk?: number;
  /** Value heads of the linear-attention layers. */
  linearHeads?: number;
  /** FP8 scaled by square blocks (DeepSeek, Qwen) or by groups of 32 (MXFP8): run by kernels of their own. */
  fp8?: 'block' | 'mx';
}

/** The kernels a format runs on, the one made for it first. */
const LINEAR: Record<MatrixFormat, WeightKernel[]> = { bf16: ['bfloat16'], fp8: ['fp8'], nvfp4: ['nvfp4', 'fp8'], mxfp4: ['nvfp4', 'fp8'], int4: ['int4_wo'] };
const EXPERTS: Record<MatrixFormat, WeightKernel[]> = { bf16: ['bfloat16'], fp8: ['fp8', 'fp8_block'], nvfp4: ['nvfp4', 'fp8', 'fp8_block'], mxfp4: ['w4a8_mxfp4_mxfp8', 'w4a16_mxfp4', 'fp8'], int4: ['int4_wo', 'w4a16_mxfp4'] };

/**
 * The first of the kernels measured on the card. Where none was, the BF16 one stands in with the bytes and the rate of
 * the format: its coefficients say how near a kernel comes to the datasheet.
 */
function measured<T>(kernels: readonly WeightKernel[], of: Partial<Record<WeightKernel, T>>): { q: WeightKernel; c: T } {
  const q = kernels.find((f) => of[f]);
  return q ? { q, c: of[q] as T } : { q: kernels[0] as WeightKernel, c: of.bfloat16 as T };
}
const MODULE_WEIGHTS: Record<MatrixFormat, string> = { bf16: 'bfloat16', fp8: 'fp8_block', nvfp4: 'nvfp4', mxfp4: 'fp8_block', int4: 'nvfp4' };

/**
 * Small operations between the kernels (norms, activations, copies): µs each. Not measured by NVIDIA; the round number
 * that leaves the calculation, with the tables of vLLM 0.32, neither fast nor slow on 195 runs of vLLM 0.24 to 0.34.
 */
const SMALL_US = 4;
/** Bandwidth they reach. */
const SMALL_SHARE = 0.8;
/**
 * A layer that searches scores every key it kept before it reads the few entries it found: for a request that writes, the
 * bytes of the keys at a share of the memory's speed; for a prompt, some operations a token and key value. What NVIDIA's
 * whole layers of DeepSeek V3.2 and GLM-5 take with the length of the conversation is this search and nothing else (the
 * same layers without it take none). A card without such a layer gets the middle of the five that have one.
 */
const SEARCH = { bytes: 1.44, pair: 152 };
/** Bytes and values of a key of those layers. */
const KEY = { bytes: 132, size: 128 };
function searchOf(k: CardKernels): typeof SEARCH {
  const own = k.modules.filter((m) => m.kind === 'dsa' && !m.shares);
  const middle = (of: (m: Module) => number) => own.map(of).sort((a, b) => a - b)[Math.floor(own.length / 2)];
  // The coefficients of the conversation's length, on their own and for each head (tables.ts), for 32 heads.
  const long = (c: readonly number[]) => ((c.at(-2) as number) + (c.at(-1) as number) * 32) / 1e6;
  return {
    bytes: middle((m) => (long(m.write) * k.rates.bandwidth) / KEY.bytes) ?? SEARCH.bytes,
    pair: middle((m) => (long(m.read) * k.rates.bf16) / KEY.size) ?? SEARCH.pair,
  };
}
/** INT4 weights are unpacked and multiplied as BF16. NVIDIA did not measure it; 16 runs of Qwen3-32B-AWQ on five cards (FastGPU) put it this much above BF16. */
const INT4_UNPACK = 1.4;

const dot = (c: readonly number[], x: readonly number[]) => c.reduce((a, v, i) => a + v * (x[i] as number), 0);
const minus = (a: readonly number[], b: readonly number[]) => a.map((v, i) => v - (b[i] as number));

/** What a card does on paper, as the kernels count it. */
export function ratesOf(gpu: Pick<Gpu, 'bandwidthGBs' | 'tflops'>): Rates {
  const bf16 = (gpu.tflops.bf16 as number) * 1e12;
  const fp8 = gpu.tflops.fp8 === null ? bf16 : gpu.tflops.fp8 * 1e12;
  return { bandwidth: gpu.bandwidthGBs * 1e9, bf16, fp8, fp4: gpu.tflops.fp4 === null ? fp8 : gpu.tflops.fp4 * 1e12 };
}

/** "MiniMaxM3SparseForConditionalGeneration" and "MiniMaxM3ForCausalLM" are one architecture. */
const architecture = (name: string) => name.replace(/For\w+|Sparse/g, '');

/** The modules measured for the model's architecture: the nearest formats, one for each kind of layer; `searching`: the share of those layers that search, where the module does. */
function modulesOf(k: CardKernels, s: SpeedShape, kv: KvFormat): { module: Module; layers: number; searching: number }[] {
  const names = new Set(s.architectures.map(architecture));
  const own = k.modules.filter((m) => names.has(architecture(m.architecture)));
  if (own.length === 0) return [];
  const main = s.matrices.layers.filter((m) => m.attention).sort((a, b) => b.out * b.in - a.out * a.in)[0];
  const weights = MODULE_WEIGHTS[main?.format ?? 'bf16'];
  const doubt = (m: Module) => (m.kv === kv ? 0 : 4) + (m.weights === weights ? 0 : m.weights === 'bfloat16' ? 2 : 1);
  const best = (of: Module[]) => [...of].sort((a, b) => doubt(a) - doubt(b))[0] as Module;
  const ratios = Object.entries(s.ratios ?? {});
  if (ratios.length === 0 || own.every((m) => m.ratio === undefined)) {
    // Layers that read what the one before them found do without a search: measured apart, or what the search adds is left out.
    const sparse = (all: boolean) => s.kv.groups.reduce((a, g) => a + (g.index || (all && g.sparse) ? g.layers : 0), 0);
    const searching = s.ratios || sparse(true) === 0 ? 1 : sparse(false) / sparse(true);
    const [search, share] = [own.filter((m) => !m.shares), own.filter((m) => m.shares)];
    if (search.length === 0) return [];
    if (searching === 1 || share.length === 0) return [{ module: best(search), layers: s.layers, searching }];
    return [
      { module: best(search), layers: s.layers * searching, searching: 1 },
      { module: best(share), layers: s.layers * (1 - searching), searching: 1 },
    ];
  }
  return ratios.map(([ratio, layers]) => {
    const near = Math.min(...own.map((m) => Math.abs((m.ratio ?? 1) - Number(ratio))));
    return { module: best(own.filter((m) => Math.abs((m.ratio ?? 1) - Number(ratio)) === near)), layers, searching: 1 };
  });
}

/** The step cost of the model on `tp` cards. Undefined when the card's generation was not measured. */
export function stepCost(k: CardKernels, gpu: Pick<Gpu, 'bandwidthGBs' | 'tflops'> & Partial<Pick<Gpu, 'link'>>, s: SpeedShape, tp: number, kv: KvFormat): StepCost {
  const r = ratesOf(gpu);
  const cost: StepCost = { fixed: 0, token: 0, write: [0, 0], read: [0, 0], look: [], word: [0, 0] };
  const perLayer = (layers: number, us: number) => (cost.fixed += layers * us);

  /** A matrix's fixed time and its time per token. */
  const linear = (format: MatrixFormat, out: number, into: number): [number, number] => {
    const { q, c } = measured(LINEAR[format], k.linear);
    const none = linearTerms(r, q, 0, out, into);
    const unpack = format === 'int4' && !k.linear.int4_wo ? INT4_UNPACK : 1;
    return [dot(c, none), unpack * dot(c, minus(linearTerms(r, q, 1, out, into), none))];
  };
  const modules = modulesOf(k, s, kv);
  let attentionFixed = 0;
  for (const m of s.matrices.layers) {
    const [fixed, token] = linear(m.format, m.split === 'out' ? m.out / tp : m.out, m.split === 'in' ? m.in / tp : m.in);
    if (modules.length > 0 && m.attention) {
      attentionFixed += (m.count * fixed) / s.layers;
      continue;
    }
    cost.fixed += m.count * fixed;
    cost.token += m.count * token;
  }
  if (s.matrices.head) cost.word = linear('bf16', s.matrices.head.out / tp, s.matrices.head.in);

  const e = s.matrices.experts;
  if (e) {
    const shape: ExpertShape = { hidden: e.hidden, inner: e.inner, tp, count: e.count, perToken: e.perToken, ep: 1 };
    const own = EXPERTS[e.format];
    // FP8 in square blocks runs on a kernel of its own; in groups of 32 (MXFP8) on either; all other formats on theirs.
    const runs = e.format === 'fp8' && s.fp8 === 'mx' ? own.filter((f) => k.experts[f]).map((f) => measured([f], k.experts)) : [measured(e.format === 'fp8' && s.fp8 === 'block' ? [...own].reverse() : own, k.experts)];
    const loads = [4, 64, 1024];
    const slow = ({ q, c }: { q: WeightKernel; c: number[] }) => loads.reduce((a, m) => a + Math.log(dot(c, expertTerms(r, q, m, shape))), 0);
    const [{ q, c }] = runs.flatMap(({ q, c }) => c.map((one) => ({ q, c: one }))).sort((a, b) => slow(a) - slow(b)) as [{ q: WeightKernel; c: number[] }];
    // Split into the fixed part, the experts read and what each token adds.
    const [none, one] = [expertTerms(r, q, 0, shape), expertTerms(r, q, 1, shape)];
    const hit = one[1] as number;
    const read = ((c[1] as number) * hit + (c[2] as number) * (one[2] as number)) / hit;
    perLayer(e.layers, dot(c, none));
    cost.token += e.layers * [3, 4, 5].reduce((a, i) => a + (c[i] as number) * (one[i] as number), 0);
    cost.experts = { all: e.layers * read * e.count, miss: Math.log(1 - Math.min(0.999999, e.perToken / e.count)) };
  }

  const fastest = (all: number[][] | undefined, x: number[]) => all && [...all].sort((a, b) => dot(a, x) - dot(b, x))[0];
  const usual = writeTerms(r, kv, 32, 2048, { query: 32, kv: 8, size: 128 });
  const w = (fastest(k.write[kv], usual) ?? fastest(k.write.bfloat16, usual)) as number[];
  const rd = (k.read[kv] ?? k.read.bfloat16)?.[0] as number[];
  if (modules.length > 0) {
    const heads = s.heads / tp;
    // Modules are measured with short waits between their kernels: never dearer than the same kernels one by one.
    const [wf, rf] = [attentionFixed + (w[0] as number), attentionFixed + (rd[0] as number) + (rd[3] as number)];
    const look = [...MODULE_WINDOWS, null].map((window) => ({ window, write: 0, read: 0 }));
    // A sibling card: its arithmetic for the tokens, its memory for the conversations.
    const [flops, memory] = [k.rates.fp8 / r.fp8, k.rates.bandwidth / r.bandwidth];
    for (const { module: m, layers, searching } of modules) {
      const [a, b] = [m.write, m.read] as [number[], number[]];
      const at = (c: number[], i: number) => c[i] as number;
      cost.write[0] += layers * Math.min(at(a, 0) + at(a, 1) * heads, wf);
      cost.write[1] += layers * flops * (at(a, 2) + at(a, 3) * heads);
      cost.read[0] += layers * Math.min(at(b, 0) + at(b, 1) * heads + at(b, 2), rf);
      cost.read[1] += layers * flops * (at(b, 3) + at(b, 4) * heads);
      const back = [
        [at(a, 4), at(b, 5)],
        [at(a, 5), at(b, 6)],
        [searching * (at(a, 6) + at(a, 7) * heads), searching * (at(b, 7) + at(b, 8) * heads)],
      ] as [number, number][];
      back.forEach(([write, read], i) => {
        const l = look[i] as (typeof look)[number];
        l.write += layers * memory * write;
        l.read += layers * flops * read;
      });
    }
    cost.look = look.filter((l) => l.write > 0 || l.read > 0);
  } else {
    const search = searchOf(k);
    for (const g of s.kv.groups) {
      if (g.index && s.topk) {
        const keys = g.layers * Math.max(1, g.index.heads / tp);
        const bytes = g.index.bytes ?? g.index.size * KV_BYTES[kv];
        cost.look.push({ window: null, write: ((keys * search.bytes * bytes) / r.bandwidth) * 1e6, read: ((keys * search.pair * g.index.size) / r.bf16) * 1e6 });
      }
      // A compressor's sums and a search key alone are no attention of their own.
      if (g.bytes || g.keyLength === 0) continue;
      const h = { query: s.heads / tp, kv: s.kv.latent ? g.kvHeads : Math.max(1, g.kvHeads / tp), size: g.keyLength };
      const [none, one] = [writeTerms(r, kv, 1, 0, h), writeTerms(r, kv, 1, 1, h)];
      cost.write[0] += g.layers * (w[0] as number);
      cost.write[1] += g.layers * ((w[3] as number) + (w[4] as number) * (none[4] as number));
      cost.read[0] += g.layers * ((rd[0] as number) + (rd[3] as number));
      cost.read[1] += g.layers * (rd[2] as number) * (none[4] as number);
      const every = g.every ?? 1;
      const found = (g.index || g.sparse) && s.topk ? s.topk * every : null;
      cost.look.push({ window: g.window ?? found, write: (g.layers * dot(w.slice(1, 3), one.slice(1, 3))) / every, read: (g.layers * (rd[1] as number) * (one[2] as number)) / every });
    }
  }
  if (s.kv.recurrentLayers > 0 && k.recurrent) {
    const heads = (s.linearHeads ?? s.heads) / tp;
    const [a, b] = [k.recurrent.write, k.recurrent.read] as [[number, number, number], [number, number, number]];
    cost.write[0] += s.kv.recurrentLayers * a[0];
    cost.write[1] += s.kv.recurrentLayers * (a[1] + a[2] * heads);
    cost.read[0] += s.kv.recurrentLayers * b[0];
    cost.read[1] += s.kv.recurrentLayers * (b[1] + b[2] * heads);
  }

  // Two all-reduces a layer: after the attention and after the feed-forward.
  if (tp > 1) {
    const near = [...k.reduce].sort((a, b) => Math.abs(Math.log(a.gpus / tp)) - Math.abs(Math.log(b.gpus / tp)))[0];
    if (near) {
      // Cards that cannot reach each other's memory (GeForce) send every byte twice, through the server's.
      const hops = gpu.link === 'pcie-host' ? 2 : 1;
      perLayer(s.layers, 2 * near.latency);
      cost.token += 2 * s.layers * s.hidden * 2 * hops * near.perByte * ((tp - 1) / tp);
    }
  }
  const moved = 2 * (2 * s.hidden + 2 * s.hidden) * 2 + (e ? 0 : (3 * s.inner * 2) / tp);
  perLayer(s.layers, SMALL_US * (e ? 6 : 9));
  cost.token += ((s.layers * moved) / (SMALL_SHARE * r.bandwidth)) * 1e6;
  return cost;
}
