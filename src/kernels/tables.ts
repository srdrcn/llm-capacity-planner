/**
 * NVIDIA's measured kernel times (AIConfigurator's tables, Apache-2.0: one file per kernel and card, a row for each
 * size measured on vLLM), each kernel condensed to the few coefficients of a sum of physical terms: a call's fixed part,
 * the bytes it moves at the card's memory bandwidth and the arithmetic at its peak rate. A coefficient of 1 is the
 * datasheet's speed, so a set can be carried over to a sibling card with no table of its own.
 */
import { zstdDecompressSync } from 'node:zlib';
import { parquetRead } from 'hyparquet';
import { fitTimes, type Rows } from './fit';

/** Weight formats as the tables name them, and the bytes of one value. */
export const WEIGHT_BYTES = { bfloat16: 2, fp8: 1, fp8_block: 1, nvfp4: 0.5625, int4_wo: 0.53, w4a16_mxfp4: 0.53, w4a8_mxfp4_mxfp8: 0.53 } as const;
export type WeightKernel = keyof typeof WEIGHT_BYTES;
export type KvFormat = 'bfloat16' | 'fp8';
export const KV_BYTES: Record<KvFormat, number> = { bfloat16: 2, fp8: 1 };

/** What a card can do on paper: bytes a second, and FLOP a second by weight format. */
export interface Rates {
  bandwidth: number;
  bf16: number;
  fp8: number;
  fp4: number;
}

/** Peak FLOP a second of a kernel: packed INT4 and the MXFP4 with BF16 inputs multiply in BF16. */
export function peak(r: Rates, kernel: WeightKernel): number {
  if (kernel === 'bfloat16' || kernel === 'int4_wo' || kernel === 'w4a16_mxfp4') return r.bf16;
  return kernel === 'nvfp4' ? r.fp4 : r.fp8;
}

/** An attention layer measured whole (projections included), for the architecture its table names. */
export interface Module {
  architecture: string;
  kind: string;
  kv: string;
  weights: string;
  /** Tokens an entry of its cache stands for (DeepSeek V4), when it compresses them. */
  ratio?: number;
  /** Reads what the search of the layer before it found (GLM-5.2 and later), without one of its own. */
  shares?: true;
  write: number[];
  read: number[];
}

/** Everything fitted on one card. All coefficients give microseconds with the terms of this module. */
export interface CardKernels {
  /** The card's name in the package (h100_sxm). */
  system: string;
  /** Compute capability × 10. */
  sm: number;
  /** Cards of a server of this kind. */
  perServer?: number;
  rates: Rates;
  linear: Partial<Record<WeightKernel, number[]>>;
  /** Several kernels may run a format: the engine's choice depends on the version, the fastest is assumed. */
  experts: Partial<Record<WeightKernel, number[][]>>;
  write: Partial<Record<KvFormat, number[][]>>;
  read: Partial<Record<KvFormat, number[][]>>;
  /** All-reduce over a number of cards: the wait of a call, and its time per byte beyond the ring's (n − 1)/n. */
  reduce: { gpus: number; latency: number; perByte: number }[];
  modules: Module[];
  /** Linear-attention layers (Gated DeltaNet), all their kernels together. */
  recurrent?: { write: number[]; read: number[] };
}

const US = 1e6;

// The terms of each kernel (microseconds at the datasheet's speed), used to fit and to compute alike.

/** A matrix of `n` outputs × `k` inputs on `m` tokens. */
export const linearTerms = (r: Rates, q: WeightKernel, m: number, n: number, k: number) => [1, k / 1024, ((m * (n + k) * 2) / r.bandwidth) * US, ((n * k * WEIGHT_BYTES[q]) / r.bandwidth) * US, ((2 * m * n * k) / peak(r, q)) * US];

export interface ExpertShape {
  hidden: number;
  /** Inner size of one expert, and the cards that split it. */
  inner: number;
  tp: number;
  /** Experts of a layer, how many a token uses, and the cards that share them out. */
  count: number;
  perToken: number;
  ep: number;
}

export function expertTerms(r: Rates, q: WeightKernel, m: number, s: ExpertShape): number[] {
  const inner = s.inner / s.tp;
  const hit = (s.count / s.ep) * (1 - (1 - Math.min(1, s.perToken / s.count)) ** m);
  const routed = (m * s.perToken) / s.ep;
  return [
    1,
    hit,
    ((hit * 3 * s.hidden * inner * WEIGHT_BYTES[q]) / r.bandwidth) * US,
    ((2 * routed * 3 * s.hidden * inner) / peak(r, q)) * US,
    ((routed * (2 * s.hidden + 2 * inner) * 2) / r.bandwidth) * US,
    ((m * s.hidden * 2) / r.bandwidth) * US,
  ];
}

/** Heads on one card: query heads, key and value heads, and their size. */
export interface Heads {
  query: number;
  kv: number;
  size: number;
}

/** `b` requests writing, each looking back at `s` tokens. */
export const writeTerms = (r: Rates, kv: KvFormat, b: number, s: number, h: Heads) => [
  1,
  ((2 * b * h.kv * h.size * s * KV_BYTES[kv]) / r.bandwidth) * US,
  ((4 * b * h.query * h.size * s) / r.bf16) * US,
  b,
  ((b * (h.query + 2 * h.kv) * h.size * 2) / r.bandwidth) * US,
];

/** `n` prompt tokens read in `b` prompts; `pairs`: twice the tokens before each, summed (n² for one whole prompt). */
export const readTerms = (r: Rates, b: number, n: number, pairs: number, h: Heads) => [1, ((2 * h.query * h.size * pairs) / r.bf16) * US, ((n * (h.query + 2 * h.kv) * h.size * 2) / r.bandwidth) * US, b];

/** Modules read ahead at most this many tokens at full price, then at a lower one: their attention is sparse. */
export const MODULE_WINDOWS = [2048, 4096] as const;
export const moduleWriteTerms = (heads: number, b: number, s: number) => [1, heads, b, b * heads, ...MODULE_WINDOWS.map((w) => b * Math.min(s, w)), b * s, b * heads * s];
export const moduleReadTerms = (heads: number, b: number, n: number, before: number) => [1, heads, b, n, n * heads, ...MODULE_WINDOWS.map((w) => n * Math.min(before, w)), n * before, n * heads * before];
export const recurrentTerms = (tokens: number, heads: number) => [1, tokens, tokens * heads];

/** A table by columns; a column the table does not have is undefined. */
export interface Table {
  rows: number;
  number(column: string): (row: number) => number;
  text(column: string): (row: number) => string;
  has(column: string): boolean;
}

/** Reads the columns of a parquet file. */
export async function readTable(file: Buffer): Promise<Table> {
  const buffer = new Uint8Array(file).buffer;
  const columns = new Map<string, ArrayLike<unknown>[]>();
  await parquetRead({
    file: buffer,
    compressors: { ZSTD: (input) => zstdDecompressSync(input) },
    onChunk: ({ columnName, columnData }) => {
      const parts = columns.get(columnName) ?? [];
      parts.push(columnData);
      columns.set(columnName, parts);
    },
  });
  const length = (name: string) => (columns.get(name) ?? []).reduce((a, p) => a + p.length, 0);
  /** The parts of a column behind each other, each value through `as` once. */
  const joined = <T extends { [row: number]: unknown }>(name: string, into: T, as: (v: unknown) => T[number]): T => {
    let row = 0;
    for (const part of columns.get(name) ?? []) for (let i = 0; i < part.length; i++) into[row++] = as(part[i]) as T[number];
    return into;
  };
  return {
    rows: length('latency'),
    number: (name) => {
      const all = joined(name, new Float64Array(length(name)), (v) => Number(v ?? 0));
      return (row) => all[row] ?? 0;
    },
    text: (name) => {
      const all = joined(name, new Array<string>(length(name)), (v) => String(v ?? ''));
      return (row) => all[row] ?? '';
    },
    has: (name) => columns.has(name),
  };
}

/** Fewer rows than this say nothing, and more than this nothing new. */
const ENOUGH = 30;
const PLENTY = 4000;
/** Takes a share of the rows evenly, without falling into step with the grid the sizes were measured on. */
const taken = (row: number, share: number) => share >= 1 || (row * 0.6180339887498949) % 1 < share;

/** The rows of a table by a label, those with a label only, each as the terms of its kernel; fitted one by one. */
function fitted(t: Table, terms: number, label: (row: number) => string | undefined, of: (row: number) => number[] | undefined): Map<string, number[]> {
  const latency = t.number('latency');
  const groups = new Map<string, number[]>();
  for (let i = 0; i < t.rows; i++) {
    const key = label(i);
    if (key === undefined || !(latency(i) > 0)) continue;
    const known = groups.get(key);
    if (known) known.push(i);
    else groups.set(key, [i]);
  }
  const out = new Map<string, number[]>();
  // The one measured on the most sizes first: it is the engine's own choice, the others fill its gaps.
  for (const [key, all] of [...groups].sort((a, b) => b[1].length - a[1].length)) {
    const rows: Rows = { terms, x: [], time: [] };
    for (const i of all) {
      const x = taken(i, PLENTY / all.length) ? of(i) : undefined;
      if (!x) continue;
      for (const v of x) rows.x.push(v);
      rows.time.push(latency(i) * 1000);
    }
    if (rows.time.length >= ENOUGH) out.set(key, fitTimes(rows));
  }
  return out;
}

/** Coefficients by format, the kernels of a format side by side. */
function byFormat<K extends string>(fits: Map<string, number[]>): Partial<Record<K, number[][]>> {
  const out: Partial<Record<K, number[][]>> = {};
  for (const [key, c] of fits) {
    const format = key.split('|')[0] as K;
    out[format] = [...(out[format] ?? []), c];
  }
  return out;
}

const isWeight = (q: string): q is WeightKernel => q in WEIGHT_BYTES;

export function fitLinear(t: Table, r: Rates): CardKernels['linear'] {
  const [q, source] = [t.text('gemm_dtype'), t.text('kernel_source')];
  const [m, n, k] = [t.number('m'), t.number('n'), t.number('k')];
  const fits = fitted(
    t,
    5,
    (i) => (isWeight(q(i)) ? `${q(i)}|${source(i)}` : undefined),
    // The sizes of language models' layers.
    (i) => (n(i) >= 512 && k(i) >= 512 && n(i) <= 70_000 && k(i) <= 30_000 && m(i) <= 16_384 ? linearTerms(r, q(i) as WeightKernel, m(i), n(i), k(i)) : undefined),
  );
  const out: CardKernels['linear'] = {};
  for (const [format, all] of Object.entries(byFormat<WeightKernel>(fits))) out[format as WeightKernel] = all[0] as number[];
  return out;
}

export function fitExperts(t: Table, r: Rates): CardKernels['experts'] {
  const [q, source, spread] = [t.text('moe_dtype'), t.text('kernel_source'), t.text('distribution')];
  const num = Object.fromEntries(['num_tokens', 'hidden_size', 'inter_size', 'topk', 'num_experts', 'moe_tp_size', 'moe_ep_size'].map((c) => [c, t.number(c)])) as Record<string, (row: number) => number>;
  const of = (c: string, i: number) => (num[c] as (row: number) => number)(i);
  return byFormat<WeightKernel>(
    fitted(
      t,
      6,
      // Tokens spread over the experts as in real text: a few are asked for much more often.
      (i) => (isWeight(q(i)) && (!t.has('distribution') || spread(i) === 'power_law_1.01') ? `${q(i)}|${source(i)}` : undefined),
      (i) => {
        const [tp, ep, perToken] = [of('moe_tp_size', i), of('moe_ep_size', i), of('topk', i)];
        if (of('num_tokens', i) > 32_768 || tp * ep > 8 || (t.has('distribution') && (perToken < 4 || perToken > 10))) return undefined;
        return expertTerms(r, q(i) as WeightKernel, of('num_tokens', i), { hidden: of('hidden_size', i), inner: of('inter_size', i), tp, count: of('num_experts', i), perToken, ep });
      },
    ),
  );
}

/** The attention kernels; Triton's fallback is left out where another one is measured. */
export function fitAttention(t: Table, r: Rates, writing: boolean): Partial<Record<KvFormat, number[][]>> {
  const [kv, source] = [t.text('kv_cache_dtype'), t.text('kernel_source')];
  const [b, isl, step, window] = [t.number('batch_size'), t.number('isl'), t.number('step'), t.number('window_size')];
  const [query, kvHeads, size] = [t.number('num_heads'), t.number('num_key_value_heads'), t.number('head_dim')];
  const fits = fitted(
    t,
    writing ? 5 : 4,
    (i) => (kv(i) in KV_BYTES ? `${kv(i)}|${source(i)}` : undefined),
    (i) => {
      const h = { query: query(i), kv: kvHeads(i), size: size(i) };
      if (h.size > 256 || h.query < 4) return undefined;
      const w = window(i) || Number.POSITIVE_INFINITY;
      if (writing) return b(i) <= 512 ? writeTerms(r, kv(i) as KvFormat, b(i), Math.min(step(i) + isl(i), w), h) : undefined;
      const s = isl(i);
      return b(i) * s <= 65_536 && s >= 64 ? readTerms(r, b(i), b(i) * s, b(i) * (s > w ? 2 * s * w - w * w : s * s), h) : undefined;
    },
  );
  const best = new Map([...fits].filter(([key]) => !/triton/.test(key)));
  for (const [key, c] of fits) if (![...best.keys()].some((k) => k.split('|')[0] === key.split('|')[0])) best.set(key, c);
  return byFormat<KvFormat>(best);
}

const median = (v: number[]) => [...v].sort((a, b) => a - b)[Math.floor(v.length / 2)] as number;

export function fitReduce(t: Table): CardKernels['reduce'] {
  const [gpus, size, latency, backend] = [t.number('num_gpus'), t.number('message_size'), t.number('latency'), t.text('backend')];
  const compiled = Array.from({ length: t.rows }, (_, i) => i).filter((i) => !t.has('backend') || backend(i).includes('graph'));
  const out: CardKernels['reduce'] = [];
  for (const n of [...new Set(compiled.map(gpus))].sort((a, b) => a - b)) {
    // Sizes are values of two bytes.
    const at = compiled.filter((i) => gpus(i) === n).map((i) => ({ bytes: size(i) * 2, us: latency(i) * 1000 }));
    const [small, large] = [at.filter((x) => x.bytes <= 4096), at.filter((x) => x.bytes > 1e6)];
    if (n < 2 || small.length === 0 || large.length === 0) continue;
    const wait = median(small.map((x) => x.us));
    out.push({ gpus: n, latency: wait, perByte: median(large.map((x) => (x.us - wait) / x.bytes)) / ((n - 1) / n) });
  }
  return out;
}

/** One of the two halves of an attention module's measurements. */
export function fitModule(t: Table, writing: boolean): Map<string, number[]> {
  const [arch, kv, weights, source, op] = [t.text('architecture'), t.text('kv_cache_dtype'), t.text('gemm_type'), t.text('kernel_source'), t.text('op_name')];
  const [b, isl, step, heads, tp, ratio, latency] = [t.number('batch_size'), t.number('isl'), t.number('step'), t.number('num_heads'), t.number('tp_size'), t.number('compress_ratio'), t.number('latency')];
  return fitted(
    t,
    writing ? 8 : 9,
    (i) => ((t.has('tp_size') && tp(i) !== 1) || latency(i) > 2000 ? undefined : [arch(i), kv(i), weights(i), ratio(i), op(i).endsWith('_skip_indexer') ? 'shares' : '', source(i)].join('|')),
    (i) => {
      if (writing) return b(i) <= 512 ? moduleWriteTerms(heads(i), b(i), step(i) + isl(i)) : undefined;
      const n = b(i) * isl(i);
      return n <= 40_000 && isl(i) >= 16 ? moduleReadTerms(heads(i), b(i), n, step(i) + isl(i) / 2) : undefined;
    },
  );
}

/** Both halves of a module joined; of several kernels the fastest at a usual load. */
export function joinModule(kind: string, write: Map<string, number[]>, read: Map<string, number[]>): Module[] {
  const at = (c: number[], x: number[]) => c.reduce((a, v, i) => a + v * (x[i] as number), 0);
  const fastest = (m: Map<string, number[]>, x: number[]) => {
    const out = new Map<string, number[]>();
    for (const [key, c] of m) {
      const name = key.slice(0, key.lastIndexOf('|'));
      const known = out.get(name);
      if (!known || at(c, x) < at(known, x)) out.set(name, c);
    }
    return out;
  };
  const reads = fastest(read, moduleReadTerms(32, 1, 2048, 1024));
  return [...fastest(write, moduleWriteTerms(32, 64, 2048))].flatMap(([key, w]) => {
    const r = reads.get(key);
    const [architecture, kv, weights, ratio, shares] = key.split('|') as [string, string, string, string, string];
    return r ? [{ architecture, kind, kv, weights, ...(Number(ratio) > 0 ? { ratio: Number(ratio) } : {}), ...(shares ? { shares: true as const } : {}), write: w, read: r }] : [];
  });
}

export function fitRecurrent(t: Table): NonNullable<CardKernels['recurrent']> | undefined {
  const [phase, source] = [t.text('phase'), t.text('kernel_source')];
  const [b, n, heads] = [t.number('batch_size'), t.number('num_tokens'), t.number('num_v_heads')];
  const fits = fitted(t, 3, (i) => `${phase(i)}|${source(i)}`, (i) => (b(i) <= 512 && n(i) <= 20_000 ? recurrentTerms(phase(i) === 'generation' ? b(i) : n(i), heads(i)) : undefined));
  const sum = (of: string) => [...fits].filter(([k]) => k.startsWith(`${of}|`)).reduce((a, [, c]) => a.map((v, j) => v + (c[j] as number)), [0, 0, 0]);
  return fits.size > 0 ? { write: sum('generation'), read: sum('context') } : undefined;
}
