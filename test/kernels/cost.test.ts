import { describe, expect, it } from 'vitest';
import kernels from '../../data/kernels.json';
import { ratesOf, stepCost, type SpeedShape } from '../../src/kernels/cost';
import { expertTerms, linearTerms, moduleReadTerms, moduleWriteTerms, readTerms, recurrentTerms, writeTerms, type CardKernels, type KvFormat } from '../../src/kernels/tables';
import type { Matrix } from '../../src/planner/matrices';
import { stepUs, type StepCost } from '../../src/sizing/step';

const all = kernels.cards as unknown as CardKernels[];
const system = (name: string) => all.find((c) => c.system === name)!;
const b200 = { bandwidthGBs: 7700, tflops: { bf16: 2250, fp8: 4500, fp4: 9000 } };
const k = system('b200_sxm');
const r = ratesOf(b200);
const dot = (c: readonly number[], x: readonly number[]) => c.reduce((a, v, i) => a + v * x[i]!, 0);

const matrix = (over: Partial<Matrix> = {}): Matrix => ({ split: 'out', out: 4096, in: 4096, format: 'bf16', count: 1, attention: false, ...over });
const shape = (over: Partial<SpeedShape> = {}): SpeedShape => ({
  layers: 1,
  hidden: 4096,
  heads: 32,
  inner: 0,
  matrices: { layers: [] },
  kv: { groups: [], recurrentLayers: 0, recurrentBytesPerSeq: 0 },
  architectures: [],
  ...over,
});
/** The small operations every layer has, whatever its kernels. */
const small = (tokens: number, experts = false) => 4 * (experts ? 6 : 9) + ((2 * (4 * 4096) * 2 * tokens) / (0.8 * r.bandwidth)) * 1e6;
const cost = (s: Partial<SpeedShape>, tp = 1, kv: KvFormat = 'bfloat16', card = k, gpu: Parameters<typeof stepCost>[1] = b200) => stepCost(card, gpu, shape(s), tp, kv);
const reading = (c: StepCost, tokens: number, before = 0) => stepUs(c, { writing: 0, context: 0, reading: tokens, before });
const writing = (c: StepCost, requests: number, context = 0) => stepUs(c, { writing: requests, context });

describe('ratesOf', () => {
  it('a format the card has no arithmetic for runs in the next one', () => {
    expect(ratesOf({ bandwidthGBs: 1000, tflops: { bf16: 100, fp8: null, fp4: null } })).toEqual({ bandwidth: 1e12, bf16: 1e14, fp8: 1e14, fp4: 1e14 });
    expect(ratesOf({ bandwidthGBs: 1000, tflops: { bf16: 100, fp8: 200, fp4: null } }).fp4).toBe(2e14);
  });
});

describe('stepCost: the kernels a layer calls, added up', () => {
  it('a matrix: its kernel at this size, for any number of tokens', () => {
    const c = cost({ matrices: { layers: [matrix({ out: 8192, format: 'fp8', count: 3 })] } });
    for (const m of [1, 100, 5000]) expect(reading(c, m)).toBeCloseTo(3 * dot(k.linear.fp8!, linearTerms(r, 'fp8', m, 8192, 4096)) + small(m), 6);
  });

  it('split over cards: the output, the input or nothing, and the cards wait for each other twice a layer', () => {
    const c = cost({ matrices: { layers: [matrix({ out: 8192 }), matrix({ split: 'in', in: 8192 }), matrix({ split: 'none', out: 64 })] } }, 4);
    const m = 1000;
    const part = (out: number, into: number) => dot(k.linear.bfloat16!, linearTerms(r, 'bfloat16', m, out, into));
    const reduce = k.reduce.find((x) => x.gpus === 4)!;
    const wait = 2 * (reduce.latency + m * 4096 * 2 * reduce.perByte * 0.75);
    expect(reading(c, m)).toBeCloseTo(part(2048, 4096) + part(4096, 2048) + part(64, 4096) + wait + small(m), 6);
    // GeForce cards send every byte through the server's memory; an unknown number of cards takes the nearest one measured.
    const geforce = cost({}, 2, 'bfloat16', k, { ...b200, link: 'pcie-host' });
    const direct = cost({}, 2, 'bfloat16', k, { ...b200, link: 'pcie-p2p' });
    const two = k.reduce.find((x) => x.gpus === 2)!;
    expect(reading(geforce, m) - reading(direct, m)).toBeCloseTo(2 * m * 4096 * 2 * two.perByte * 0.5, 6);
    expect(cost({}, 16).fixed).toBeCloseTo(36 + 2 * k.reduce.find((x) => x.gpus === 8)!.latency, 6);
    expect(cost({}, 2, 'bfloat16', { ...k, reduce: [] }).fixed).toBe(36);
  });

  it('a format without a kernel of its own runs on the next best, INT4 unpacked first', () => {
    const one = (format: Matrix['format'], card: CardKernels) => reading(cost({ matrices: { layers: [matrix({ format })] } }, 1, 'bfloat16', card), 100) - small(100);
    const h100 = system('h100_sxm');
    expect(one('nvfp4', h100)).toBeCloseTo(dot(h100.linear.fp8!, linearTerms(r, 'fp8', 100, 4096, 4096)), 6);
    expect(one('mxfp4', k)).toBeCloseTo(dot(k.linear.nvfp4!, linearTerms(r, 'nvfp4', 100, 4096, 4096)), 6);
    const a100 = system('a100_sxm');
    // Nothing but BF16 was measured: its coefficients with the bytes and the rate of FP8.
    expect(one('fp8', a100)).toBeCloseTo(dot(a100.linear.bfloat16!, linearTerms(r, 'fp8', 100, 4096, 4096)), 6);
    const plain = dot(a100.linear.bfloat16!, linearTerms(r, 'int4_wo', 100, 4096, 4096));
    const none = dot(a100.linear.bfloat16!, linearTerms(r, 'int4_wo', 0, 4096, 4096));
    expect(one('int4', a100)).toBeCloseTo(none + 1.4 * (plain - none), 6);
    expect(one('int4', { ...a100, linear: { ...a100.linear, int4_wo: a100.linear.bfloat16! } })).toBeCloseTo(plain, 6);
  });

  it('words are chosen by the head, in BF16, one for each request that writes', () => {
    const c = cost({ matrices: { layers: [], head: { out: 150_000, in: 4096 } } }, 2);
    const words = (n: number) => dot(k.linear.bfloat16!, linearTerms(r, 'bfloat16', n, 75_000, 4096));
    expect(writing(c, 9) - writing(c, 8)).toBeGreaterThan(0);
    expect(c.word[0] + 7 * c.word[1]).toBeCloseTo(words(7), 6);
  });

  it('attention: what is written and what is read, each looking back at the conversation', () => {
    const kv = { groups: [{ layers: 40, kvHeads: 8, keyLength: 128, valueLength: 128 }], recurrentLayers: 0, recurrentBytesPerSeq: 0 };
    const h = { query: 32, kv: 8, size: 128 };
    const c = cost({ layers: 40, kv }, 1, 'fp8');
    const [w, rd] = [k.write.fp8![0]!, k.read.fp8![0]!];
    expect(writing(c, 20, 3000)).toBeCloseTo(40 * dot(w, writeTerms(r, 'fp8', 20, 3000, h)) + 40 * small(20), 6);
    // One whole prompt of 2,000 tokens: each token has half of it before itself on average.
    expect(reading(c, 2000, 2000 * 1000)).toBeCloseTo(40 * dot(rd, readTerms(r, 1, 2000, 2000 ** 2, h)) + 40 * small(2000), 6);
    // Split over 16 cards the heads for keys and values are fewer than the cards: each holds one.
    const split = cost({ kv }, 16);
    expect(split.look[0]!.write).toBeCloseTo(40 * dot(k.write.bfloat16![0]!.slice(1, 3), writeTerms(r, 'bfloat16', 1, 1, { query: 2, kv: 1, size: 128 }).slice(1, 3)), 9);
    // A latent cache is repeated on every card.
    expect(cost({ kv: { ...kv, latent: true } }, 16).look[0]!.write).toBeGreaterThan(split.look[0]!.write);
    // Of two kernels the engine takes the faster.
    const two = { ...k, write: { bfloat16: [k.write.bfloat16![0]!.map((v) => 3 * v), k.write.bfloat16![0]!] } };
    expect(cost({ kv }, 1, 'bfloat16', two).write).toEqual(cost({ kv }).write);
    // The FP8 cache was not measured on the A100: the plain one stands in.
    const a100 = system('a100_sxm');
    expect(writing(cost({ kv }, 1, 'fp8', a100), 5, 100)).toBeGreaterThan(0);
  });

  it('looks back no further than a window, or than the entries sparse attention finds', () => {
    const group = { layers: 1, kvHeads: 8, keyLength: 128, valueLength: 128 };
    const kv = (groups: SpeedShape['kv']['groups']) => ({ groups, recurrentLayers: 0, recurrentBytesPerSeq: 0 });
    const windows = (groups: SpeedShape['kv']['groups'], topk?: number) => cost({ kv: kv(groups), ...(topk ? { topk } : {}) }).look.map((l) => l.window);
    expect(windows([group, { ...group, window: 1024 }])).toEqual([null, 1024]);
    const index = { heads: 4, size: 32 };
    // The search itself goes over all of it.
    expect(windows([{ ...group, index }], 2048)).toEqual([null, 2048]);
    expect(windows([{ ...group, index, every: 4 }], 512)).toEqual([null, 2048]);
    expect(windows([{ ...group, index }])).toEqual([null]);
    // A layer that shares the search of the one before it, and one that only searches.
    expect(windows([{ ...group, sparse: true }], 2048)).toEqual([2048]);
    expect(windows([{ ...group, keyLength: 0, index }], 2048)).toEqual([null]);
    // An entry for every 4 tokens is a quarter of the work; a compressor's own sums and a bare search key are none.
    const [whole, part] = [cost({ kv: kv([group]) }), cost({ kv: kv([{ ...group, every: 4 }]) })];
    expect(part.look[0]!.write).toBeCloseTo(whole.look[0]!.write / 4, 9);
    expect(cost({ kv: kv([{ ...group, bytes: 512 }, { ...group, keyLength: 0 }]) }).look).toEqual([]);
  });

  it('a search costs what NVIDIA measured of it in whole layers of the card, and as on the others where they did not', () => {
    const key = { heads: 1, size: 128, bytes: 132 };
    const s = { kv: { groups: [{ layers: 1, kvHeads: 1, keyLength: 576, valueLength: 0, index: key }], recurrentLayers: 0, recurrentBytesPerSeq: 0, latent: true }, topk: 2048 };
    const searchOn = (card: CardKernels) => cost(s, 1, 'bfloat16', card, { bandwidthGBs: card.rates.bandwidth / 1e9, tflops: { bf16: card.rates.bf16 / 1e12, fp8: card.rates.fp8 / 1e12, fp4: card.rates.fp4 / 1e12 } }).look[0]!;
    const layers = (card: CardKernels) => card.modules.filter((m) => /^(DeepseekV32|GlmMoeDsa)/.test(m.architecture) && !m.shares);
    const seen = all.filter((card) => layers(card).length > 0);
    expect(seen.length).toBeGreaterThanOrEqual(4);
    // In bytes at the memory's speed and in operations, as every card has its own.
    const [bytes, pairs]: [number[], number[]] = [[], []];
    for (const card of seen) {
      const search = searchOn(card);
      const [write, read] = [layers(card).map((m) => m.write[6]! + 32 * m.write[7]!), layers(card).map((m) => m.read[7]! + 32 * m.read[8]!)];
      for (const [own, measured] of [[search.write, write], [search.read, read]] as const) {
        expect(measured.filter((us) => us < own * 1.0001).length, card.system).toBeGreaterThanOrEqual(measured.length / 2);
        expect(measured.filter((us) => us > own * 0.9999).length, card.system).toBeGreaterThanOrEqual(measured.length / 2);
      }
      bytes.push(search.write * card.rates.bandwidth);
      pairs.push(search.read * card.rates.bf16);
    }
    const other = system('l40s');
    expect(layers(other)).toEqual([]);
    for (const [own, on] of [[searchOn(other).write * other.rates.bandwidth, bytes], [searchOn(other).read * other.rates.bf16, pairs]] as const) {
      expect(own).toBeGreaterThan(Math.min(...on));
      expect(own).toBeLessThan(Math.max(...on));
    }
    // Keys summed up for 4 tokens are a quarter of the work; heads of a search are split like those of the attention; keys in BF16 take twice FP8's bytes.
    const search = (index: object, tp = 1, kv: KvFormat = 'bfloat16') => cost({ ...s, kv: { ...s.kv, groups: [{ ...s.kv.groups[0]!, index: index as typeof key }] } }, tp, kv).look[0]!;
    expect(search({ heads: 1, size: 32, bytes: 33 }).read * 4).toBeCloseTo(search(key).read, 12);
    expect(search({ heads: 4, size: 128 }, 2).write * 2).toBeCloseTo(search({ heads: 4, size: 128 }).write, 12);
    expect(search({ heads: 1, size: 128 }).write).toBeCloseTo(2 * search({ heads: 1, size: 128 }, 1, 'fp8').write, 12);
  });

  it('experts: those a step reads, never more than there are, and what each token adds', () => {
    const experts = { layers: 2, count: 128, perToken: 8, hidden: 4096, inner: 1024, format: 'fp8' as const };
    const c = cost({ layers: 2, matrices: { layers: [], experts } });
    const s = { hidden: 4096, inner: 1024, tp: 1, count: 128, perToken: 8, ep: 1 };
    const fastest = (m: number, kinds: ('fp8' | 'fp8_block')[]) => kinds.flatMap((q) => k.experts[q]!.map((x) => dot(x, expertTerms(r, q, m, s))));
    for (const m of [1, 30, 4000]) expect(fastest(m, ['fp8']).some((t) => Math.abs(reading(c, m) - 2 * small(m, true) - 2 * t) < 0.01), `${m} tokens`).toBe(true);
    // Weights scaled by blocks run on a kernel of their own; MXFP8 on whichever is faster.
    const typical = (c: StepCost) => reading(c, 64);
    const block = cost({ layers: 2, matrices: { layers: [], experts }, fp8: 'block' });
    const mx = cost({ layers: 2, matrices: { layers: [], experts }, fp8: 'mx' });
    expect(fastest(64, ['fp8_block']).some((t) => Math.abs(typical(block) - 2 * small(64, true) - 2 * t) < 0.01)).toBe(true);
    expect(typical(mx)).toBeLessThanOrEqual(Math.min(typical(c), typical(block)) + 1e-9);
    // Every expert used by every token.
    expect(reading(cost({ matrices: { layers: [], experts: { ...experts, perToken: 128 } } }), 1)).toBeGreaterThan(reading(cost({ matrices: { layers: [], experts } }), 1));
  });

  it('linear attention has kernels of its own, where they were measured', () => {
    const kv = { groups: [], recurrentLayers: 30, recurrentBytesPerSeq: 1 };
    const c = cost({ layers: 30, kv, linearHeads: 64 }, 2);
    const base = cost({ layers: 30 }, 2);
    expect(writing(c, 10) - writing(base, 10)).toBeCloseTo(30 * dot(k.recurrent!.write, recurrentTerms(10, 32)), 6);
    expect(reading(c, 500) - reading(base, 500)).toBeCloseTo(30 * dot(k.recurrent!.read, recurrentTerms(500, 32)), 6);
    // Without a number of its own, the heads of the rest.
    expect(writing(cost({ layers: 30, kv }), 10)).toBeCloseTo(30 * small(10) + 30 * dot(k.recurrent!.write, recurrentTerms(10, 32)), 6);
    const { recurrent: _, ...bare } = k;
    expect(writing(cost({ layers: 30, kv }, 1, 'bfloat16', bare), 10)).toBeCloseTo(30 * small(10), 6);
  });
});

describe('stepCost: attention measured whole', () => {
  const kv = { groups: [{ layers: 60, kvHeads: 8, keyLength: 128, valueLength: 128 }], recurrentLayers: 0, recurrentBytesPerSeq: 0 };
  const attention = matrix({ out: 6144, format: 'fp8', count: 60, attention: true });
  const m3 = { layers: 60, heads: 48, kv, matrices: { layers: [attention] } };

  it('takes the place of the kernels and the matrices of that attention', () => {
    const c = cost({ ...m3, architectures: ['MiniMaxM3SparseForConditionalGeneration'] }, 1, 'fp8');
    const m = k.modules.find((x) => x.architecture === 'MiniMaxM3ForCausalLM' && x.kv === 'fp8' && x.weights === 'fp8_block')!;
    const token = (c.write[1] + c.look.reduce((a, l) => a + l.write * Math.min(6000, l.window ?? 6000), 0)) / 60;
    const by = (b: number) => dot(m.write, moduleWriteTerms(48, b, 6000));
    expect(token).toBeCloseTo(by(2) - by(1), 6);
    const n = c.read[1] + c.look.reduce((a, l) => a + l.read * Math.min(1000, l.window ?? 1000), 0);
    const read = (tokens: number) => dot(m.read, moduleReadTerms(48, 1, tokens, 1000));
    expect(n / 60).toBeCloseTo(read(2) - read(1), 6);
    // Never dearer a step than the same kernels one by one.
    const apart = cost({ ...m3, architectures: ['SomethingElse'] }, 1, 'fp8');
    expect(c.fixed + c.write[0]).toBeLessThanOrEqual(apart.fixed + apart.write[0] + 1e-9);
  });

  it('layers that share a search do without the part that grows with the whole conversation (GLM-5.3)', () => {
    const [own, shared] = [{ kvHeads: 1, keyLength: 576, valueLength: 0, index: { heads: 1, size: 128, bytes: 132 }, sparse: true as const }, { kvHeads: 1, keyLength: 576, valueLength: 0, sparse: true as const }];
    const of = (groups: SpeedShape['kv']['groups'], card: CardKernels) => cost({ layers: 78, heads: 64, kv: { groups, recurrentLayers: 0, recurrentBytesPerSeq: 0, latent: true }, architectures: ['GlmMoeDsaForCausalLM'], topk: 2048 }, 1, 'bfloat16', card);
    const [every, few] = [[{ layers: 78, ...own }], [{ layers: 21, ...own }, { layers: 57, ...shared }]];
    // Measured apart, each kind of layer has its own times.
    const glm = k.modules.filter((m) => m.architecture === 'GlmMoeDsaForCausalLM');
    const kind = (shares?: true) => ({ ...k, modules: glm.filter((m) => m.shares === shares) });
    expect(kind(true).modules.length).toBeGreaterThan(0);
    const alone = { ...k, modules: kind(true).modules.map(({ shares: _, ...m }) => m) };
    const [searching, sharing, both] = [of(every, k), of(every, alone), of(few, k)];
    for (const step of [(c: StepCost) => reading(c, 500, 3000), (c: StepCost) => writing(c, 16, 20_000)]) {
      expect(step(both)).toBeCloseTo((21 * step(searching) + 57 * step(sharing)) / 78, 6);
      expect(step(both)).toBeLessThan(step(searching));
    }
    // Layers that search were not measured: the model's kernels one by one.
    expect(of(few, kind(true))).toEqual(of(few, { ...k, modules: [] }));
    // Only those that search were: the search is left out of the rest.
    const [all, some] = [of(every, kind()), of(few, kind())];
    const whole = (c: StepCost) => c.look.find((l) => l.window === null)!;
    expect(whole(some).write / whole(all).write).toBeCloseTo(21 / 78, 9);
    expect(whole(some).read / whole(all).read).toBeCloseTo(21 / 78, 9);
    expect(some.look.filter((l) => l.window)).toEqual(all.look.filter((l) => l.window));
    expect([some.fixed, some.write, some.read]).toEqual([all.fixed, all.write, all.read]);
  });

  it('takes the nearest formats when its own were not measured', () => {
    const only = (kvs: string, weights: string) => ({ ...k, modules: k.modules.filter((x) => x.architecture.startsWith('MiniMax') && x.kv === kvs && x.weights === weights) });
    const of = (card: CardKernels, s: Partial<SpeedShape> = {}) => cost({ ...m3, architectures: ['MiniMaxM3ForCausalLM'], ...s }, 1, 'fp8', card);
    const both = { ...k, modules: [...only('bfloat16', 'fp8_block').modules, ...only('fp8', 'bfloat16').modules] };
    expect(of(both)).toEqual(of(only('fp8', 'bfloat16')));
    const formats = { ...k, modules: [...only('fp8', 'bfloat16').modules, ...only('fp8', 'nvfp4').modules] };
    expect(of(formats)).toEqual(of(only('fp8', 'nvfp4')));
    // The format of the attention is that of its largest matrix.
    const mixed = [matrix({ out: 64, count: 60, attention: true }), matrix({ out: 6144, format: 'nvfp4', count: 60, attention: true })];
    expect(of(formats, { matrices: { layers: mixed } }).write).toEqual(of(only('fp8', 'nvfp4'), { matrices: { layers: mixed } }).write);
    // A model whose attention matrices are not known is taken as BF16.
    expect(of(formats, { matrices: { layers: [] } }).write).toEqual(of(only('fp8', 'bfloat16'), { matrices: { layers: [] } }).write);
  });

  it('a card with less memory bandwidth or arithmetic than the one measured is slower in proportion', () => {
    const s = { ...m3, architectures: ['MiniMaxM3ForCausalLM'] };
    const [own, half] = [cost(s, 1, 'fp8'), cost(s, 1, 'fp8', k, { bandwidthGBs: 3850, tflops: { bf16: 2250, fp8: 2250, fp4: 9000 } })];
    expect(half.write[1] / own.write[1]).toBeCloseTo(2, 6);
    expect(half.look.at(-1)!.write / own.look.at(-1)!.write).toBeCloseTo(2, 6);
    expect(half.read[1] / own.read[1]).toBeCloseTo(2, 6);
  });

  it('layers that compress their conversations differently have modules of their own (DeepSeek V4)', () => {
    const names = [...new Set(k.modules.filter((m) => m.ratio).map((m) => m.architecture))];
    expect(names.length).toBeGreaterThan(0);
    const ratios = [...new Set(k.modules.filter((m) => m.architecture === names[0]).map((m) => m.ratio ?? 1))].sort((a, b) => a - b);
    expect(ratios.length).toBeGreaterThan(1);
    const [low, high] = [ratios[0]!, ratios.at(-1)!];
    const of = (by: Record<number, number>) => cost({ layers: 10, heads: 64, kv, architectures: [names[0]!], ratios: by }, 1, 'bfloat16');
    const mixed = of({ [low]: 4, [high]: 6 });
    expect(mixed.write[1]).toBeCloseTo(0.4 * of({ [low]: 10 }).write[1] + 0.6 * of({ [high]: 10 }).write[1], 6);
    // Layers measured without a word on it keep every token.
    const plain = { ...k, modules: k.modules.map(({ ratio, ...m }) => (ratio === low ? m : { ...m, ...(ratio ? { ratio } : {}) })) };
    expect(cost({ layers: 10, heads: 64, kv, architectures: [names[0]!], ratios: { 1: 10 } }, 1, 'bfloat16', plain).write).toEqual(of({ [low]: 10 }).write);
    // A ratio that was not measured takes the nearest.
    expect(of({ [high * 2]: 10 }).write).toEqual(of({ [high]: 10 }).write);
  });
});
