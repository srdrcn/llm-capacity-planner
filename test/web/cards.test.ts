import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { catalog } from '../../src/cli/run';
import { archOf } from '../../src/planner/compat';
import { joinCards, liveCards, MORE_SPECS_URL, parseSkus, parseSpecs, parseTables, segmentOf, SKU_URLS, SPECS_URL } from '../../src/web/cards';
import { RENTS_URL } from '../../src/web/rent';

const SKUS = readFileSync('test/fixtures/cards/skus.txt', 'utf8');
const SPECS = readFileSync('test/fixtures/cards/specs.csv', 'utf8');
const TABLES = readFileSync('test/fixtures/cards/tables.html', 'utf8');
const RENTS = readFileSync('test/fixtures/cards/rents.csv', 'utf8');
const more = parseTables(TABLES);
const cards = joinCards(SKUS, SPECS, more);
const card = (name: string) => cards.find((c) => c.gpu.name === name)!;
const sku = (name: string, over: Record<string, string> = {}) => {
  const body = { tflops: '90', memory: '[48]', computeCapability: '8.9', msrp: '7000', power: '300', releaseYear: '2023', ...over };
  return `    ${name}: {\n${Object.entries(body)
    .map(([k, v]) => `        ${k}: ${v},\n`)
    .join('')}    },\n`;
};

describe('parseSkus', () => {
  it('reads the table as text, quoted names and separators included', () => {
    const skus = parseSkus(SKUS);
    expect(skus.find((s) => s.name === 'B300')).toEqual({ name: 'B300', memoryGB: 288, cc: 10, tflops: 1232, priceUsd: 45_000, powerW: 1400, year: 2026 });
    expect(skus.map((s) => s.name)).toContain('RTX PRO 6000 WS');
  });

  it('takes the first memory a language model has room in, whose price it is, and leaves out entries without a figure it needs', () => {
    const src = `exports.NVIDIA_SKUS = {\n${sku('A', { memory: '[12, 40, 80]', msrp: '1_000' })}${sku('B', { memory: '[8, 16]' })}${sku('C', { msrp: '0' })}${sku('D', { memory: '[]' })}};`;
    expect(parseSkus(src).map((s) => [s.name, s.memoryGB, s.priceUsd])).toEqual([['A', 40, 1000], ['B', 16, 7000]]);
    expect(parseSkus('something else')).toEqual([]);
    expect(parseSkus('exports.NVIDIA_SKUS = {\n    "E 1": {\n        tflops: 90,\n    },\n};')).toEqual([]);
  });
});

describe('parseSpecs', () => {
  it('keeps NVIDIA rows with a bandwidth', () => {
    const specs = parseSpecs(SPECS);
    expect(specs.some((s) => s.tokens.includes('mi300x'))).toBe(false);
    expect(specs.find((s) => s.tokens.join(' ') === 'b200')).toEqual({ tokens: ['b200'], memoryGB: 180, bandwidthGBs: 7700, bf16: 2250, fp8: 4500, fp4: 9000, linkGBs: 1800 });
  });
});

describe('parseTables', () => {
  const of = (...name: string[]) => more.filter((s) => name.every((n, i) => s.tokens[i] === n)).map((s) => [s.memoryGB, s.bandwidthGBs, s.board]);

  it('follows cells that span rows and columns', () => {
    // Memory type, bus and clocks of these stand in the rows above them.
    expect(of('rtx', '5090').slice(-1)).toEqual([[32, 1792, undefined]]);
    expect(of('rtx', '5080')).toEqual([[16, 960, undefined]]);
    expect(of('rtx', 'pro', '6000')).toEqual([[96, 1792, undefined], [96, 1792, undefined]]);
  });

  it('a card in several sizes or boards has a row of each', () => {
    expect(of('rtx', 'pro', '5000')).toEqual([[48, 1344, undefined], [72, 1344, undefined]]);
    expect(of('h100')).toEqual([[80, 2039, 'pcie'], [64, 3352, 'sxm'], [80, 3352, 'sxm'], [96, 3352, 'sxm']]);
    expect(of('b200')).toEqual([[180, 8000, 'sxm']]);
  });

  it('leaves out boards of several chips, and tables of something else', () => {
    expect(of('c870')).toEqual([[1.5, 76.8, 'pcie']]);
    expect(of('d870')).toEqual([]);
    expect(parseTables('<table><tr><th>Model</th></tr><tr><td>RTX 9000</td></tr></table>')).toEqual([]);
    expect(parseTables('<table><tr><th>Bandwidth</th></tr><tr><td>5</td></tr></table>')).toEqual([]);
  });

  it('a cell that spans more rows than there are ends with the table; a row without a name is no card', () => {
    const head = '<tr><th>Bandwidth (GB/s)</th><th>Size (GB)</th><th>Model</th></tr>';
    expect(parseTables(`<table>${head}<tr><td rowspan="3">1,500</td><td>48</td><td>RTX 9000</td></tr><tr><td>24</td><td>RTX 9001</td></tr></table>`)).toEqual([
      { tokens: ['rtx', '9000'], memoryGB: 48, bandwidthGBs: 1500 },
      { tokens: ['rtx', '9001'], memoryGB: 24, bandwidthGBs: 1500 },
    ]);
    expect(parseTables(`<table>${head}<tr><td>1,500</td><td>48</td></tr></table>`)).toEqual([]);
  });

  it('a row that ends early has nothing in the columns after', () => {
    expect(parseTables('<table><tr><th>Model</th><th>Bandwidth (GB/s)</th><th>Size (GB)</th></tr><tr><td>RTX 9000</td><td>1,500</td></tr><tr><td>RTX 9001</td></tr></table>')).toEqual([]);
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
    for (const no of ['T4', 'RTX 4080', 'RTX 4090 Mobile']) expect(names).not.toContain(no);
  });

  it('finds the newest cards in the third table', () => {
    expect(joinCards(SKUS, SPECS).map((c) => c.gpu.name)).not.toContain('RTX 5090');
    expect(card('RTX 5090').gpu).toMatchObject({ bandwidthGBs: 1792, nominalGB: 32, segment: 'consumer' });
  });

  it('knows the cards that only come in a server of eight', () => {
    expect(cards.filter((c) => c.soldIn > 1).map((c) => [c.gpu.name, c.soldIn])).toEqual([['B300', 8], ['B200', 8]]);
    // Without the third table too: no board for a slot draws as much. Should one appear, it is sold alone.
    expect(joinCards(SKUS, SPECS).filter((c) => c.soldIn > 1).map((c) => c.gpu.name)).toEqual(['B300', 'B200']);
    const board = parseTables('<table><tr><th>Model</th><th>Size (GB)</th><th>Bandwidth (GB/s)</th><th>Notes, form factor</th></tr><tr><td>B200 GPU accelerator</td><td>180</td><td>8,000</td><td>PCIe card</td></tr></table>');
    expect(joinCards(SKUS, SPECS, board).filter((c) => c.soldIn > 1).map((c) => c.gpu.name)).toEqual(['B300']);
  });

  it('gives a card missing from the second table the bandwidth of its twin, the lowest of several', () => {
    expect(card('L40S').gpu.bandwidthGBs).toBe(864);
    const table = 'Hardware name,Manufacturer,Memory (bytes),Memory bandwidth (byte/s)\nNVIDIA L41,NVIDIA,4.8e10,9e11\nNVIDIA L42,NVIDIA,,8e11\n';
    const made = joinCards(`NVIDIA_SKUS = {\n${sku('L41')}${sku('L42', { tflops: '91' })}${sku('L43', { tflops: '92' })}${sku('L44', { tflops: '200' })}};`, table);
    expect(made.map((c) => [c.gpu.name, c.gpu.bandwidthGBs])).toEqual([
      ['L41', 900],
      ['L42', 800],
      ['L43', 800],
    ]);
  });

  it('derives the tensor speed of an HBM card the table gives in part', () => {
    const one = `NVIDIA_SKUS = {\n${sku('B250', { tflops: '100', memory: '[200]', computeCapability: '10.0' })}};`;
    const [c] = joinCards(one, 'Hardware name,Manufacturer,Tensor-FP16/BF16 performance (FLOP/s),Memory bandwidth (byte/s)\nNVIDIA B250,NVIDIA,1e15,8e12\n');
    expect(c!.gpu.tflops).toEqual({ bf16: 1000, fp8: 2000, fp4: 4000 });
    expect(c!.gpu).toMatchObject({ link: 'pcie-p2p', nvlinkDomain: 1 });
  });
});

describe('liveCards', () => {
  const pages: Record<string, string> = { [SPECS_URL]: SPECS, [MORE_SPECS_URL]: TABLES, [RENTS_URL]: RENTS };
  const site = (over: Record<string, () => Response> = {}): typeof fetch =>
    ((url: string) => Promise.resolve((over[url] ?? (() => new Response(pages[url] ?? SKUS)))())) as unknown as typeof fetch;
  const down = () => new Response('', { status: 503 });

  it('reads every table, the second mirror when the first fails', async () => {
    const live = await liveCards(site());
    expect(live.map(({ rent: _, ...c }) => c)).toEqual(cards);
    expect(await liveCards(site({ [SKU_URLS[0]]: down }))).toEqual(live);
  });

  it('gives each card the price it is rented out for', async () => {
    const live = await liveCards(site());
    const rent = (name: string) => live.find((c) => c.gpu.name === name)?.rent;
    expect(rent('H100')).toEqual({ low: 2.02, usual: 3.72, clouds: 51 });
    // The same product in its slower make.
    expect(rent('RTX PRO 6000 Max-Q')).toEqual(rent('RTX PRO 6000'));
    expect(rent('H20')).toBeUndefined();
  });

  it('goes without the third table and the rents when they cannot be read', async () => {
    const live = await liveCards(site({ [MORE_SPECS_URL]: down, [RENTS_URL]: down }));
    expect(live).toEqual(joinCards(SKUS, SPECS));
  });

  it('fails rather than answer with nothing', async () => {
    await expect(liveCards(site({ [SPECS_URL]: () => new Response('', { status: 500 }) }))).rejects.toThrow('epoch.ai returned HTTP 500');
    await expect(liveCards(site({ [SKU_URLS[0]]: () => new Response('changed') }))).rejects.toThrow(/changed form/);
  });
});
