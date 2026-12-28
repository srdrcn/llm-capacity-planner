import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { catalog } from '../../src/cli/run';
import { archOf } from '../../src/planner/compat';
import { parseCsv } from '../../src/web/csv';
import { joinCards, liveCards, parseSkus, parseSpecs, segmentOf, SKU_URLS, SPECS_URL } from '../../src/web/cards';

const SKUS = readFileSync('test/fixtures/cards/skus.txt', 'utf8');
const SPECS = readFileSync('test/fixtures/cards/specs.csv', 'utf8');
const cards = joinCards(SKUS, SPECS);
const card = (name: string) => cards.find((c) => c.gpu.name === name)!;

describe('parseSkus', () => {
  it('reads the table as text, quoted names and separators included', () => {
    const skus = parseSkus(SKUS);
    expect(skus.find((s) => s.name === 'B300')).toEqual({ name: 'B300', memoryGB: 288, cc: 10, tflops: 1232, priceUsd: 45_000, powerW: 1400, year: 2026 });
    expect(skus.map((s) => s.name)).toContain('RTX PRO 6000 WS');
  });

  it('takes the largest memory and leaves out entries without a figure it needs', () => {
    const entry = (name: string, body: string) => `    ${name}: {\n${body}\n    },\n`;
    const full = 'tflops: 10,\nmemory: [40, 80],\ncomputeCapability: 8.0,\nmsrp: 1_000,\npower: 300,\nreleaseYear: 2020,';
    const src = `exports.NVIDIA_SKUS = {\n${entry('A', full)}${entry('B', full.replace('msrp: 1_000,', ''))}${entry('C', full.replace('memory: [40, 80],', ''))}};`;
    expect(parseSkus(src).map((s) => [s.name, s.memoryGB])).toEqual([['A', 80]]);
    expect(parseSkus('something else')).toEqual([]);
  });
});

describe('parseCsv and parseSpecs', () => {
  it('reads quoted fields, short rows and both line ends', () => {
    expect(parseCsv('a,b\r\n"x, ""y""\nz",2\n3\n')).toEqual([
      { a: 'x, "y"\nz', b: '2' },
      { a: '3', b: '' },
    ]);
  });

  it('keeps NVIDIA rows with a bandwidth', () => {
    const specs = parseSpecs(SPECS);
    expect(specs.some((s) => s.tokens.includes('mi300x'))).toBe(false);
    expect(specs.find((s) => s.tokens.join(' ') === 'b200')).toEqual({ tokens: ['b200'], memoryGB: 180, bandwidthGBs: 7700, bf16: 2250, fp8: 4500, fp4: 9000, linkGBs: 1800 });
  });
});

describe('segmentOf', () => {
  it('sorts the names into kinds of card', () => {
    expect(['B200', 'L40s', 'RTX PRO 6000 WS', 'RTX A6000', 'RTX 6000 Ada', 'RTX 5090', 'RTX 4090 Mobile', 'GTX 1080 Ti'].map(segmentOf)).toEqual(['datacenter', 'datacenter', 'workstation', 'workstation', 'workstation', 'consumer', undefined, undefined]);
  });
});

describe('joinCards', () => {
  it('gives the figures of the hand-checked catalog, from live tables alone', () => {
    const same: [string, string][] = [
      ['B200', 'b200-sxm-180gb'],
      ['H200', 'h200-sxm-141gb'],
      ['H100', 'h100-sxm5-80gb'],
      ['L40S', 'l40s-48gb'],
      ['L4', 'l4-24gb'],
      ['A100', 'a100-sxm4-80gb'],
      ['RTX PRO 6000', 'rtx-pro-6000-blackwell-workstation-96gb'],
      ['RTX 4090', 'rtx-4090-24gb'],
    ];
    for (const [name, id] of same) {
      const live = card(name).gpu;
      const known = catalog().find((g) => g.id === id)!;
      expect(Math.abs(live.cudaMiB.max / known.cudaMiB.max - 1), `${name} memory`).toBeLessThan(0.02);
      expect(Math.abs(live.bandwidthGBs / known.bandwidthGBs - 1), `${name} bandwidth`).toBeLessThan(0.05);
      expect(Math.abs((live.tflops.bf16 as number) / (known.tflops.bf16 as number) - 1), `${name} BF16`).toBeLessThan(0.07);
      expect(live.link, `${name} link`).toBe(known.link);
      expect(live.formats, `${name} formats`).toEqual(known.formats);
      expect(archOf(live.id), `${name} generation`).toBe(archOf(id));
    }
  });

  it('proposes professional cards on sale with room for a model', () => {
    const proposed = cards.filter((c) => c.proposed).map((c) => c.gpu.name);
    expect(proposed).toEqual(expect.arrayContaining(['B300', 'B200', 'H200', 'H100', 'L40S', 'RTX PRO 6000']));
    for (const no of ['H20', 'H800', 'L4', 'A100', 'RTX 4090', 'RTX 5880 Ada']) expect(proposed).not.toContain(no);
    expect(card('RTX 4090')).toMatchObject({ proposed: false, gpu: { segment: 'consumer', link: 'pcie-host', linkGBs: 16, maxPerServer: 4 } });
  });

  it('leaves out what it cannot size: too small, too old, not a card, or no known bandwidth', () => {
    const names = cards.map((c) => c.gpu.name);
    for (const no of ['T4', 'RTX 4080', 'RTX 4090 Mobile', 'RTX 5090']) expect(names).not.toContain(no);
  });

  it('gives a card missing from the second table the bandwidth of its twin, the lowest of several', () => {
    expect(card('L40S').gpu.bandwidthGBs).toBe(864);
    const sku = (name: string, tflops: number) => `    ${name}: {\n        tflops: ${tflops},\n        memory: [48],\n        computeCapability: 8.9,\n        msrp: 7000,\n        power: 300,\n        releaseYear: 2023,\n    },\n`;
    const table = 'Hardware name,Manufacturer,Memory (bytes),Memory bandwidth (byte/s)\nNVIDIA L41,NVIDIA,4.8e10,9e11\nNVIDIA L42,NVIDIA,,8e11\n';
    const made = joinCards(`NVIDIA_SKUS = {\n${sku('L41', 90)}${sku('L42', 91)}${sku('L43', 92)}${sku('L44', 200)}};`, table);
    expect(made.map((c) => [c.gpu.name, c.gpu.bandwidthGBs])).toEqual([
      ['L41', 900],
      ['L42', 800],
      ['L43', 800],
    ]);
  });

  it('derives the tensor speed of an HBM card the table gives in part', () => {
    const one = 'NVIDIA_SKUS = {\n    B250: {\n        tflops: 100,\n        memory: [200],\n        computeCapability: 10.0,\n        msrp: 1,\n        power: 1,\n        releaseYear: 2025,\n    },\n};';
    const [c] = joinCards(one, 'Hardware name,Manufacturer,Tensor-FP16/BF16 performance (FLOP/s),Memory bandwidth (byte/s)\nNVIDIA B250,NVIDIA,1e15,8e12\n');
    expect(c!.gpu.tflops).toEqual({ bf16: 1000, fp8: 2000, fp4: 4000 });
    expect(c!.gpu).toMatchObject({ link: 'pcie-p2p', nvlinkDomain: 1 });
  });
});

describe('liveCards', () => {
  const site = (over: Record<string, () => Response> = {}): typeof fetch =>
    ((url: string) => Promise.resolve((over[url] ?? (() => new Response(url === SPECS_URL ? SPECS : SKUS)))())) as unknown as typeof fetch;

  it('reads both tables, the second mirror when the first fails', async () => {
    expect(await liveCards(site())).toEqual(cards);
    expect(await liveCards(site({ [SKU_URLS[0]]: () => new Response('', { status: 503 }) }))).toEqual(cards);
  });

  it('fails rather than answer with nothing', async () => {
    await expect(liveCards(site({ [SPECS_URL]: () => new Response('', { status: 500 }) }))).rejects.toThrow('epoch.ai returned HTTP 500');
    await expect(liveCards(site({ [SKU_URLS[0]]: () => new Response('changed') }))).rejects.toThrow(/changed form/);
  });
});
