import { describe, expect, it } from 'vitest';
import kernels from '../../data/kernels.json';
import { isCard, latestRelease, measuredFor, newer, PACKAGE_URL, readKernels } from '../../src/kernels/package';
import type { CardKernels } from '../../src/kernels/tables';
import { B200, b200Files, pypi, WHEEL_URL, zip } from '../helpers/wheel';

const card = (name: string, cc: number, bandwidthGBs: number) => ({ name, cc, bandwidthGBs });
const b200 = card('B200', 10, 7700);
const SYSTEM = 'aiconfigurator_core/systems/b200_sxm.yaml';
const files = b200Files();
const without = (...names: string[]) => Object.fromEntries(Object.entries(files).filter(([f]) => !names.some((n) => f.includes(`/${n}_perf`))));

describe('latestRelease', () => {
  it('is the wheel of the latest version, with the day it was published', async () => {
    const r = await latestRelease(pypi({ x: 'y' }, '1.2.3'));
    expect(r).toEqual({ version: '1.2.3', published: '2027-01-02', url: WHEEL_URL, size: zip({ x: 'y' }).length });
  });

  it('fails when the site does, or when there is no wheel', async () => {
    const site = (res: () => Response) => ((url: string) => Promise.resolve(url === PACKAGE_URL ? res() : new Response('', { status: 404 }))) as unknown as typeof fetch;
    await expect(latestRelease(site(() => new Response('', { status: 503 })))).rejects.toThrow('pypi.org returned HTTP 503');
    await expect(latestRelease(site(() => Response.json({ info: { version: '2' }, urls: [] })))).rejects.toThrow(/not published as a wheel/);
  });
});

describe('newer', () => {
  it('compares versions by their numbers', () => {
    expect(newer('0.12.0', '0.9.9')).toBeGreaterThan(0);
    expect(newer('0.12', '0.12.1')).toBeLessThan(0);
    expect(newer('0.12.1', '0.12')).toBeGreaterThan(0);
    expect(newer('1.0', '1')).toBe(0);
    // Letters count as nothing: a release candidate is no reason to change.
    expect(newer('0.13.0rc1', '0.13.0')).toBe(0);
  });
});

describe('isCard and measuredFor', () => {
  it('a card is measured under its own name, whatever its board', () => {
    expect(isCard('b200_sxm', 'B200')).toBe(true);
    expect(isCard('rtx_pro_6000_server', 'RTX PRO 6000')).toBe(true);
    expect(isCard('rtx_pro_6000_server', 'RTX PRO 6000 Max-Q')).toBe(false);
    expect(isCard('l40s', 'L40')).toBe(false);
  });

  it('else the card of its generation with the nearest memory bandwidth stands in', () => {
    const all = kernels.cards as unknown as CardKernels[];
    const of = (name: string, cc: number, gbs: number) => measuredFor(card(name, cc, gbs), all)?.system;
    expect(of('H100', 9, 3350)).toBe('h100_sxm');
    expect(of('H800', 9, 2000)).toBe('h100_sxm');
    expect(of('L40', 8.9, 864)).toBe('l40s');
    expect(of('RTX 5090', 12, 1792)).toBe('rtx_pro_6000_server');
    expect(of('RTX A6000', 8.6, 768)).toBe('l40s');
    expect(of('X1', 14, 9000)).toBeUndefined();
    const twins = [{ system: 'x100_sxm', sm: 90, rates: { bandwidth: 3.35e12 } }, { system: 'x200_sxm', sm: 90, rates: { bandwidth: 4.8e12 } }];
    expect(measuredFor(card('Y20', 9, 4000), twins)?.system).toBe('x100_sxm');
    expect(measuredFor(card('Y20', 9, 4300), twins)?.system).toBe('x200_sxm');
  });
});

describe('readKernels', () => {
  const read = (all: Record<string, Buffer | string>, gpus = [b200]) => readKernels(pypi(all), gpus);

  it('fits the cards asked for, from the latest tables of each, fetching nothing else', async () => {
    const seen: number[] = [];
    const heavy = Buffer.alloc(3_000_000, 7);
    const all = {
      ...files,
      // Older tables, another engine's, and a card nobody asked for.
      [Object.keys(files).find((f) => f.includes('gemm_perf'))!.replace('0.24.0', '0.9.0')]: 'not a table',
      'aiconfigurator_core/systems/data/b200_sxm/gemm/sglang/9.0/gemm_perf.parquet': 'not a table',
      'aiconfigurator_core/systems/data/a100_sxm/gemm/vllm/0.14.0/gemm_perf.parquet': heavy,
      'aiconfigurator_core/systems/a100_sxm.yaml': B200.replace('sm_version: 100', 'sm_version: 80'),
      // Described but not measured, and measured but not described.
      'aiconfigurator_core/systems/gb200.yaml': B200,
      'aiconfigurator_core/systems/x9.yaml': 'gpu:\n  power: 100\n',
      'aiconfigurator_core/systems/data/x9/gemm/vllm/0.24.0/gemm_perf.parquet': 'not a table',
      [SYSTEM]: B200,
    };
    const k = await readKernels(pypi(all, '9.9.9', seen), [b200, card('T9', 15, 100)]);
    expect([k.version, k.published, k.cards.map((c) => c.system)]).toEqual(['9.9.9', '2027-01-02', ['b200_sxm']]);
    const [c] = k.cards as [CardKernels];
    expect(c).toMatchObject({ sm: 100, perServer: 8, rates: { bandwidth: 7.7e12, bf16: 2.25e15, fp8: 4.5e15, fp4: 9e15 } });
    expect(Object.keys(c.linear).sort()).toEqual(['bfloat16', 'fp8', 'nvfp4']);
    expect(Object.keys(c.experts).sort()).toEqual(['fp8', 'fp8_block', 'nvfp4']);
    expect(c.reduce.map((r) => r.gpus)).toEqual([2, 4, 8]);
    expect(c.modules.map((m) => m.kind)).toEqual(['msa', 'msa', 'msa', 'msa']);
    expect(c.recurrent?.write).toHaveLength(3);
    expect(Math.max(...seen)).toBeLessThan(100_000);
  });

  it('a card without experts, linear attention, all-reduce or whole modules has the rest', async () => {
    const gdn = files[Object.keys(files).find((f) => f.includes('gdn_perf'))!]!;
    const some = { ...without('moe', 'gdn', 'custom_allreduce', 'msa_context_module'), 'aiconfigurator_core/systems/data/b200_sxm/odd/vllm/0.24.0/odd_generation_module_perf.parquet': gdn, 'aiconfigurator_core/systems/data/b200_sxm/odd/vllm/0.24.0/odd_context_module_perf.parquet': gdn, [SYSTEM]: B200.replace(/ {2}num_gpus.*\n/, '').replace(/ {2}fp[48]_tc.*\n/g, '') };
    const [c] = (await read(some)).cards as [CardKernels];
    expect(c).toMatchObject({ experts: {}, reduce: [], modules: [] });
    expect(c).not.toHaveProperty('recurrent');
    expect(c).not.toHaveProperty('perServer');
    // No figure for FP8 or FP4: they run as BF16.
    expect(c.rates).toEqual({ bandwidth: 7.7e12, bf16: 2.25e15, fp8: 2.25e15, fp4: 2.25e15 });
  });

  it('a release already known is not looked up again', async () => {
    const all = { ...files, [SYSTEM]: B200 };
    const site = pypi(all);
    const release = { version: '7', published: '2027-02-03', url: WHEEL_URL, size: zip(all).length };
    const get = ((url: string, init?: RequestInit) => (url === PACKAGE_URL ? Promise.reject(new Error('asked')) : site(url, init))) as typeof fetch;
    expect(await readKernels(get, [b200], release)).toMatchObject({ version: '7', published: '2027-02-03', cards: [{ system: 'b200_sxm' }] });
  });

  it('fails rather than answer without a card', async () => {
    await expect(read({ ...without('context_attention'), [SYSTEM]: B200 })).rejects.toThrow(/changed form/);
    await expect(read({ ...files, [SYSTEM]: B200 }, [card('T9', 15, 100)])).rejects.toThrow(/changed form/);
  });
});
