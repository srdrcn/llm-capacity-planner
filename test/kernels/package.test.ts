import { readFileSync } from 'node:fs';
import { describe, expect, it, vi } from 'vitest';
import kernels from '../../data/kernels.json';
import { currentRevision, isCard, listUrl, measuredFor, newer, PIN_URL, readKernels, readRelease, tableUrl } from '../../src/kernels/package';
import { fitReduce, readTable, type CardKernels } from '../../src/kernels/tables';
import { aisim, B200, b200Files, placeOf, revisionOf } from '../helpers/dataset';
import { outside } from '../helpers/live';

const card = (name: string, cc: number, bandwidthGBs: number) => ({ name, cc, bandwidthGBs });
const b200 = card('B200', 10, 7700);
const files = b200Files();
const without = (...names: string[]) => Object.fromEntries(Object.entries(files).filter(([f]) => !names.some((n) => f.includes(`/${n}_perf`))));

describe('currentRevision and readRelease', () => {
  it('the state of the dataset AISim works with, its day and its files', async () => {
    const get = outside(aisim({ 'data/a.parquet': 'x' }));
    const revision = await currentRevision(get);
    expect(revision).toBe(revisionOf('9'));
    expect(await readRelease(get, revision)).toEqual({ revision, published: '2027-01-02', files: ['README.md', 'data/a.parquet'] });
  });

  it('fails when a site does, or when AISim names no revision', async () => {
    const pin = (page: string | (() => Response)) => outside({ [PIN_URL]: page });
    await expect(currentRevision(pin(() => new Response('', { status: 503 })))).rejects.toThrow('raw.githubusercontent.com returned HTTP 503');
    for (const page of ['{}', '{"revision":"main"}', '{"revision":"../../other"}']) await expect(currentRevision(pin(page))).rejects.toThrow(/no longer names the revision/);
    await expect(readRelease(pin('{}'), revisionOf('1'))).rejects.toThrow('huggingface.co returned HTTP 404');
  });

  it('waits as long as a site that was asked too often says, and asks once more', async () => {
    const busy = (headers: Record<string, string>, times: number) => {
      let n = 0;
      return outside({ [PIN_URL]: () => (n++ < times ? new Response('', { status: 429, headers }) : Response.json({ revision: revisionOf('9') })) });
    };
    expect(await currentRevision(busy({ ratelimit: '"resolvers";r=0;t=0' }, 1))).toBe(revisionOf('9'));
    expect(await currentRevision(busy({ 'retry-after': 'Mon, 04 Jan 2027 10:00:00 GMT' }, 1))).toBe(revisionOf('9'));
    await expect(currentRevision(busy({ 'retry-after': '0' }, 2))).rejects.toThrow('returned HTTP 429');
    vi.useFakeTimers();
    try {
      const slow = currentRevision(busy({}, 1));
      const done = vi.fn();
      void slow.then(done);
      await vi.advanceTimersByTimeAsync(59_000);
      expect(done).not.toHaveBeenCalled();
      await vi.advanceTimersByTimeAsync(1000);
      expect(await slow).toBe(revisionOf('9'));
    } finally {
      vi.useRealTimers();
    }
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
  const read = (all: Record<string, Buffer | string>, gpus = [b200], cards?: Record<string, string>) => readKernels(outside(aisim(all, cards)), gpus);

  it('fits the cards asked for, from the latest tables of each, fetching nothing else', async () => {
    const seen: string[] = [];
    const all = {
      ...files,
      // Older tables, another engine's, and a card nobody asked for.
      [placeOf('gemm', '0.9.0')]: 'not a table',
      [placeOf('gemm', '9.0', 'b200_sxm', 'sglang')]: 'not a table',
      [placeOf('gemm', '0.14.0', 'a100_sxm')]: 'not a table',
      // Measured but not described, described in another way, and without its main table.
      [placeOf('gemm', '0.24.0', 'gb200')]: 'not a table',
      [placeOf('gemm', '0.24.0', 'x9')]: 'not a table',
      [placeOf('moe', '0.24.0', 'x10')]: 'not a table',
    };
    const cards = { b200_sxm: B200, a100_sxm: B200.replace('sm_version: 100', 'sm_version: 80'), x9: 'gpu:\n  power: 100\n', x10: B200 };
    const k = await readKernels(outside(aisim(all, cards), seen), [b200, card('T9', 15, 100)]);
    expect([k.engine, k.revision, k.published, k.cards.map((c) => c.system)]).toEqual(['0.24.0', revisionOf('9'), '2027-01-02', ['b200_sxm']]);
    const [c] = k.cards as [CardKernels];
    expect(c).toMatchObject({ sm: 100, perServer: 8, rates: { bandwidth: 7.7e12, bf16: 2.25e15, fp8: 4.5e15, fp4: 9e15 } });
    expect(Object.keys(c.linear).sort()).toEqual(['bfloat16', 'fp8', 'nvfp4']);
    expect(Object.keys(c.experts).sort()).toEqual(['fp8', 'fp8_block', 'nvfp4']);
    expect(c.reduce.map((r) => r.gpus)).toEqual([2, 4, 8]);
    expect(c.modules.map((m) => m.kind)).toEqual(['msa', 'msa', 'msa', 'msa']);
    expect(c.recurrent?.write).toHaveLength(3);
    expect(seen.filter((u) => u.endsWith('.parquet')).sort()).toEqual(Object.keys(files).map((f) => tableUrl(revisionOf('9'), f)).sort());
  });

  it('a card without experts, linear attention, all-reduce or whole modules has the rest', async () => {
    const gdn = files[placeOf('gdn')]!;
    const some = { ...without('moe', 'gdn', 'custom_allreduce', 'msa_context_module'), [placeOf('odd_generation_module')]: gdn, [placeOf('odd_context_module')]: gdn };
    const [c] = (await read(some, [b200], { b200_sxm: B200.replace(/ {2}num_gpus.*\n/, '').replace(/ {2}fp[48]_tc.*\n/g, '') })).cards as [CardKernels];
    expect(c).toMatchObject({ experts: {}, reduce: [], modules: [] });
    expect(c).not.toHaveProperty('recurrent');
    expect(c).not.toHaveProperty('perServer');
    // No figure for FP8 or FP4: they run as BF16.
    expect(c.rates).toEqual({ bandwidth: 7.7e12, bf16: 2.25e15, fp8: 2.25e15, fp4: 2.25e15 });
  });

  it('numbers of cards the latest exchange table leaves out come from the one before, which adds nothing else', async () => {
    const seen: string[] = [];
    const newest = readFileSync('test/fixtures/kernels/two-sizes.parquet');
    const all = { ...files, [placeOf('custom_allreduce', '0.32.0')]: newest, [placeOf('custom_allreduce', '0.14.0')]: 'not needed' };
    const [c] = (await readKernels(outside(aisim(all), seen), [b200])).cards as [CardKernels];
    const [older, own] = [(await read(files)).cards[0]!.reduce, fitReduce(await readTable(newest))];
    expect(own.map((r) => r.gpus)).toEqual([4, 8]);
    expect(c.reduce).toEqual([older[0], ...own]);
    expect(seen.some((u) => u.includes('0.14.0'))).toBe(false);
  });

  it('a state already looked up is not looked up again', async () => {
    const pages = aisim(files);
    const release = { revision: revisionOf('9'), published: '2027-02-03', files: Object.keys(files) };
    const get = outside({ ...pages, [PIN_URL]: new Error('asked'), [listUrl(revisionOf('9'))]: new Error('asked') });
    expect(await readKernels(get, [b200], release)).toMatchObject({ revision: revisionOf('9'), published: '2027-02-03', cards: [{ system: 'b200_sxm' }] });
  });

  it('fails rather than answer without a card, or with a part of one', async () => {
    await expect(read(without('context_attention'))).rejects.toThrow(/changed form/);
    await expect(read(files, [card('T9', 15, 100)])).rejects.toThrow(/changed form/);
    const pages = aisim(files);
    pages[tableUrl(revisionOf('9'), placeOf('moe'))] = () => new Response('', { status: 500 });
    await expect(readKernels(outside(pages), [b200])).rejects.toThrow('huggingface.co returned HTTP 500');
  });
});
