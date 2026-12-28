import { readFileSync } from 'node:fs';
import path from 'node:path';
import { beforeAll, describe, expect, it } from 'vitest';
import kernels from '../../data/kernels.json';
import {
  expertTerms,
  fitAttention,
  fitExperts,
  fitLinear,
  fitModule,
  fitRecurrent,
  fitReduce,
  joinModule,
  linearTerms,
  moduleReadTerms,
  moduleWriteTerms,
  peak,
  readTable,
  readTerms,
  recurrentTerms,
  writeTerms,
  type CardKernels,
  type KvFormat,
  type Rates,
  type Table,
  type WeightKernel,
} from '../../src/kernels/tables';
import { quantile } from '../../src/sizing/bench';

/** The B200 on paper, and what the package's whole tables gave for it. */
const RATES: Rates = { bandwidth: 7.7e12, bf16: 2.25e15, fp8: 4.5e15, fp4: 9e15 };
const shipped = (kernels.cards as unknown as CardKernels[]).find((c) => c.system === 'b200_sxm')!;
const dot = (c: readonly number[], x: readonly number[]) => c.reduce((a, v, i) => a + v * x[i]!, 0);

type Row = Record<string, string | number>;
/** A table made of rows, as readTable gives one. */
const made = (rows: Row[]): Table => ({
  rows: rows.length,
  number: (c) => (i) => Number(rows[i]?.[c] ?? 0),
  text: (c) => (i) => String(rows[i]?.[c] ?? ''),
  has: (c) => rows.some((r) => c in r),
});

const tables: Record<string, Table> = {};
beforeAll(async () => {
  for (const name of ['gemm', 'moe', 'gdn', 'custom_allreduce', 'generation_attention', 'context_attention', 'msa_generation_module', 'msa_context_module']) tables[name] = await readTable(readFileSync(path.join('test', 'fixtures', 'kernels', `${name}_perf.parquet`)));
});

/** The middle and the ninth-in-ten miss of the times computed for the rows of a table, as shares of the measured ones. */
function missOf(t: Table, of: (row: number) => number | undefined): { middle: number; most: number } {
  const latency = t.number('latency');
  const off = Array.from({ length: t.rows }, (_, i) => {
    const us = of(i);
    return us === undefined ? [] : [Math.abs(us / (latency(i) * 1000) - 1)];
  }).flat();
  expect(off.length).toBeGreaterThan(100);
  return { middle: quantile(off, 0.5), most: quantile(off, 0.9) };
}

describe('readTable', () => {
  it('reads numbers and words by column, and says which columns there are', () => {
    const t = tables.gemm!;
    expect(t.rows).toBe(1050);
    expect([t.has('gemm_dtype'), t.has('source_file')]).toEqual([true, false]);
    expect(new Set(Array.from({ length: t.rows }, (_, i) => t.text('gemm_dtype')(i)))).toEqual(new Set(['bfloat16', 'fp8', 'nvfp4']));
    expect(t.number('m')(0)).toBeGreaterThan(0);
    // A column or a row that is not there.
    expect([t.number('nothing')(3), t.text('nothing')(3), t.number('m')(9999), t.text('gemm_dtype')(9999)]).toEqual([0, '', 0, '']);
  });

  it('an empty cell is nothing', async () => {
    const t = await readTable(readFileSync(path.join('test', 'fixtures', 'kernels', 'empty-cells.parquet')));
    expect([t.rows, t.number('ratio')(0), t.number('ratio')(1), t.text('name')(0), t.text('name')(1)]).toEqual([2, 4, 0, '', 'a']);
  });
});

describe('peak', () => {
  it('is the arithmetic a format is multiplied in', () => {
    const of = (q: WeightKernel) => peak(RATES, q);
    expect([of('bfloat16'), of('int4_wo'), of('w4a16_mxfp4')]).toEqual([2.25e15, 2.25e15, 2.25e15]);
    expect([of('fp8'), of('fp8_block'), of('w4a8_mxfp4_mxfp8'), of('nvfp4')]).toEqual([4.5e15, 4.5e15, 4.5e15, 9e15]);
  });
});

describe('the fits, on rows measured on a B200', () => {
  it('matrices: typically within 15 % of what was measured', () => {
    const t = tables.gemm!;
    const fit = fitLinear(t, RATES);
    expect(Object.keys(fit).sort()).toEqual(['bfloat16', 'fp8', 'nvfp4']);
    const at = (c: string, i: number) => t.number(c)(i);
    for (const q of ['bfloat16', 'fp8', 'nvfp4'] as const) {
      const miss = missOf(t, (i) => (t.text('gemm_dtype')(i) === q ? dot(fit[q]!, linearTerms(RATES, q, at('m', i), at('n', i), at('k', i))) : undefined));
      expect(miss.middle, q).toBeLessThan(0.15);
      // The coefficients kept in data/kernels.json, from the whole table, say the same of these rows.
      const kept = missOf(t, (i) => (t.text('gemm_dtype')(i) === q ? dot(shipped.linear[q]!, linearTerms(RATES, q, at('m', i), at('n', i), at('k', i))) : undefined));
      expect(kept.middle, q).toBeLessThan(0.15);
    }
  });

  it('experts: every kernel of a format on its own, for text whose experts are not asked for evenly', () => {
    const t = tables.moe!;
    const fit = fitExperts(t, RATES);
    expect(Object.fromEntries(Object.entries(fit).map(([q, c]) => [q, c.length]))).toEqual({ fp8: 2, fp8_block: 2, nvfp4: 3 });
    const at = (c: string, i: number) => t.number(c)(i);
    const nearest = missOf(t, (i) => {
      const q = t.text('moe_dtype')(i) as WeightKernel;
      if (t.text('distribution')(i) !== 'power_law_1.01' || at('topk', i) < 4 || at('topk', i) > 10) return undefined;
      const x = expertTerms(RATES, q, at('num_tokens', i), { hidden: at('hidden_size', i), inner: at('inter_size', i), tp: at('moe_tp_size', i), count: at('num_experts', i), perToken: at('topk', i), ep: at('moe_ep_size', i) });
      const us = at('latency', i) * 1000;
      return fit[q]!.map((c) => dot(c, x)).sort((a, b) => Math.abs(a / us - 1) - Math.abs(b / us - 1))[0];
    });
    expect(nearest.middle).toBeLessThan(0.15);
  });

  it('attention: written and read, without the fallback in Triton where a faster kernel is measured', () => {
    for (const writing of [true, false]) {
      const t = tables[writing ? 'generation_attention' : 'context_attention']!;
      const fit = fitAttention(t, RATES, writing);
      expect(Object.keys(fit).sort()).toEqual(['bfloat16', 'fp8']);
      expect([fit.fp8!.length, fit.bfloat16!.length]).toEqual([1, 1]);
      const at = (c: string, i: number) => t.number(c)(i);
      const miss = missOf(t, (i) => {
        const kv = t.text('kv_cache_dtype')(i) as KvFormat;
        if (/triton/.test(t.text('kernel_source')(i)) || (!writing && at('isl', i) < 64)) return undefined;
        const h = { query: at('num_heads', i), kv: at('num_key_value_heads', i), size: at('head_dim', i) };
        const w = at('window_size', i) || Number.POSITIVE_INFINITY;
        const [b, s] = [at('batch_size', i), at('isl', i)];
        const x = writing ? writeTerms(RATES, kv, b, Math.min(at('step', i) + s, w), h) : readTerms(RATES, b, b * s, b * (s > w ? 2 * s * w - w * w : s * s), h);
        return dot(fit[kv]![0]!, x);
      });
      expect(miss.middle, writing ? 'writing' : 'reading').toBeLessThan(0.2);
    }
  });

  it('attention modules: the two halves of an architecture together, by cache and weight format', () => {
    const [write, read] = [fitModule(tables.msa_generation_module!, true), fitModule(tables.msa_context_module!, false)];
    const all = joinModule('msa', write, read);
    expect(all.map((m) => [m.architecture, m.kind, m.kv, m.weights, m.ratio]).sort()).toEqual([
      ['MiniMaxM3ForCausalLM', 'msa', 'bfloat16', 'bfloat16', undefined],
      ['MiniMaxM3ForCausalLM', 'msa', 'bfloat16', 'nvfp4', undefined],
      ['MiniMaxM3ForCausalLM', 'msa', 'fp8', 'bfloat16', undefined],
      ['MiniMaxM3ForCausalLM', 'msa', 'fp8', 'nvfp4', undefined],
    ]);
    const t = tables.msa_generation_module!;
    const miss = missOf(t, (i) => {
      const m = all.find((x) => x.kv === t.text('kv_cache_dtype')(i) && x.weights === t.text('gemm_type')(i))!;
      return dot(m.write, moduleWriteTerms(t.number('num_heads')(i), t.number('batch_size')(i), t.number('step')(i) + t.number('isl')(i)));
    });
    expect(miss.middle).toBeLessThan(0.15);
  });

  it('linear attention: its kernels follow each other, so their times add up', () => {
    const t = tables.gdn!;
    const fit = fitRecurrent(t)!;
    expect(dot(fit.write, recurrentTerms(1, 32))).toBeGreaterThan(5);
    // Twice the tokens never take less.
    expect(dot(fit.read, recurrentTerms(4096, 32))).toBeGreaterThan(dot(fit.read, recurrentTerms(2048, 32)));
    expect(fitRecurrent(made([]))).toBeUndefined();
  });

  it('all-reduce: the wait of the compiled one, and time by the byte for large messages', () => {
    const all = fitReduce(tables.custom_allreduce!);
    expect(all.map((r) => r.gpus)).toEqual([2, 4, 8]);
    for (const r of all) {
      expect(r.latency).toBeGreaterThan(1);
      expect(r.latency).toBeLessThan(100);
      // Bytes a microsecond: between 100 and 2,000 GB/s, as NVLink gives.
      expect(1 / r.perByte / 1000).toBeGreaterThan(100);
      expect(1 / r.perByte / 1000).toBeLessThan(2000);
    }
  });
});

describe('what a table does not have', () => {
  const attention = (source: string, kv: string, n: number): Row[] => Array.from({ length: n }, (_, i) => ({ kernel_source: source, kv_cache_dtype: kv, batch_size: 1 + (i % 9), isl: 64 * (1 + (i % 5)), num_heads: 32, num_key_value_heads: 8, head_dim: 128, step: 100 * i, latency: 0.01 + 0.001 * (i % 9) }));

  it('Triton alone is better than nothing; a format nobody runs and too few rows are left out', () => {
    const fit = fitAttention(made([...attention('triton', 'fp8', 60), ...attention('trtllm', 'bfloat16', 60), ...attention('trtllm', 'int8', 60), ...attention('few', 'bfloat16', 10)]), RATES, true);
    expect(Object.fromEntries(Object.entries(fit).map(([k, c]) => [k, c.length]))).toEqual({ fp8: 1, bfloat16: 1 });
    // Kernels of heads no language model has.
    expect(fitAttention(made(attention('trtllm', 'fp8', 60).map((r) => ({ ...r, head_dim: 512 }))), RATES, true)).toEqual({});
  });

  it('rows without a time or a known format are not counted', () => {
    const rows = Array.from({ length: 80 }, (_, i) => ({ gemm_dtype: 'fp8', kernel_source: 'a', m: 2 ** (i % 12), n: 1024, k: 1024 * (1 + (i % 4)), latency: 0.01 * (1 + (i % 12)) }));
    expect(Object.keys(fitLinear(made(rows), RATES))).toEqual(['fp8']);
    expect(fitLinear(made(rows.map((r) => ({ ...r, latency: 0 }))), RATES)).toEqual({});
    expect(fitLinear(made(rows.map((r) => ({ ...r, gemm_dtype: 'int3' }))), RATES)).toEqual({});
    // Nor are matrices smaller than those of a language model.
    expect(fitLinear(made(rows.map((r) => ({ ...r, n: 64 }))), RATES)).toEqual({});
  });

  it('of thousands of rows a share taken evenly says the same', () => {
    const real = [5, 0.1, 1.2, 0.9, 1.1];
    const rows = (count: number) =>
      made(
        Array.from({ length: count }, (_, i) => {
          const [m, n, k] = [2 ** (i % 14), 512 * (1 + (i % 9)), 512 * (1 + (Math.floor(i / 14) % 11))];
          return { gemm_dtype: 'fp8', kernel_source: 'a', m, n, k, latency: dot(real, linearTerms(RATES, 'fp8', m, n, k)) / 1000 };
        }),
      );
    for (const count of [3000, 20_000]) fitLinear(rows(count), RATES).fp8!.forEach((v, i) => expect(v / real[i]!, `${count} rows, term ${i}`).toBeCloseTo(1, 4));
  });

  it('expert tables of older engines have no spread of the tokens: all their rows count', () => {
    const rows = Array.from({ length: 60 }, (_, i) => ({ moe_dtype: 'fp8', kernel_source: 'a', num_tokens: 2 ** (i % 12), hidden_size: 2048, inter_size: 512, topk: 2, num_experts: 64, moe_tp_size: 1, moe_ep_size: 1, latency: 0.02 * (1 + (i % 12)) }));
    expect(fitExperts(made(rows), RATES).fp8).toHaveLength(1);
    expect(fitExperts(made(rows.map((r) => ({ ...r, num_tokens: 1e6 }))), RATES)).toEqual({});
  });

  it('an all-reduce of one size only, or without a word on how it ran', () => {
    const row = (num_gpus: number, message_size: number, latency: number): Row => ({ num_gpus, message_size, latency });
    expect(fitReduce(made([row(1, 128, 0.001), row(1, 1e6, 0.1), row(2, 128, 0.005), row(4, 128, 0.006), row(4, 1e6, 0.026)]))).toEqual([{ gpus: 4, latency: 6, perByte: expect.closeTo(20 / 2e6 / 0.75, 9) }]);
  });

  it('modules: split over cards or of extreme times are left out; of two kernels the faster counts; a half alone says nothing', () => {
    const half = (source: string, us: number, over: Row = {}): Row[] => Array.from({ length: 60 }, (_, i) => ({ architecture: 'New', kv_cache_dtype: 'fp8', gemm_type: 'fp8', kernel_source: source, compress_ratio: 4, num_heads: 32, batch_size: 1 + (i % 7), isl: 64, step: 128 * (i % 11), tp_size: 1, latency: (us * (1 + (i % 7))) / 1000, ...over }));
    const write = fitModule(made([...half('slow', 90), ...half('fast', 40), ...half('slower', 95), ...half('split', 1, { tp_size: 2 })]), true);
    expect([...write.keys()]).toEqual(['New|fp8|fp8|4||slow', 'New|fp8|fp8|4||fast', 'New|fp8|fp8|4||slower']);
    const read = fitModule(made(half('only', 50)), false);
    const [m, ...more] = joinModule('csa', write, read);
    expect(more).toEqual([]);
    expect(m).toMatchObject({ architecture: 'New', kind: 'csa', ratio: 4 });
    expect(dot(m!.write, moduleWriteTerms(32, 1, 64))).toBeCloseTo(40, 0);
    expect(dot(m!.read, moduleReadTerms(32, 1, 64, 32))).toBeCloseTo(50, 0);
    expect(joinModule('csa', write, new Map())).toEqual([]);
    expect(fitModule(made(half('waits', 3_000_000)), true).size).toBe(0);
    // Too large to be a step of the engine.
    expect(fitModule(made(half('large', 50, { batch_size: 600 })), true).size).toBe(0);
    expect(fitModule(made(half('large', 50, { isl: 50_000 })), false).size).toBe(0);
  });

  it('layers that search and layers that read what was found are measured under one name, and told apart', () => {
    const half = (op_name: string, us: number, count = 60): Row[] => Array.from({ length: count }, (_, i) => ({ op_name, architecture: 'New', kv_cache_dtype: 'fp8', gemm_type: 'fp8', kernel_source: 'a', num_heads: 32, batch_size: 1 + (i % 7), isl: 64, step: 128 * (i % 11), tp_size: 1, latency: (us * (1 + (i % 7))) / 1000 }));
    const both = (phase: string, us: number) => made([...half(`dsa_${phase}_module`, us), ...half(`dsa_${phase}_module_skip_indexer`, us / 2, 80)]);
    const [share, search, ...more] = joinModule('dsa', fitModule(both('generation', 60), true), fitModule(both('context', 90), false));
    expect(more).toEqual([]);
    // The one measured on more sizes comes first.
    expect([share!.shares, search!.shares]).toEqual([true, undefined]);
    expect(dot(search!.write, moduleWriteTerms(32, 1, 64)) / dot(share!.write, moduleWriteTerms(32, 1, 64))).toBeCloseTo(2, 1);
    expect(dot(search!.read, moduleReadTerms(32, 1, 64, 32)) / dot(share!.read, moduleReadTerms(32, 1, 64, 32))).toBeCloseTo(2, 1);
  });

  it('a phase of the linear attention that was not measured costs nothing', () => {
    const rows = Array.from({ length: 60 }, (_, i) => ({ phase: 'generation', kernel_source: 'a', batch_size: 1 + (i % 9), num_tokens: 1, num_v_heads: 32, latency: 0.01 * (1 + (i % 9)) }));
    expect(fitRecurrent(made(rows))!.read).toEqual([0, 0, 0]);
    expect(fitRecurrent(made(rows.map((r) => ({ ...r, batch_size: 9999 }))))).toBeUndefined();
  });
});
