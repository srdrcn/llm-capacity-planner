/**
 * The NVIDIA cards the web service sizes for, read live: nothing about a card is kept in this repository.
 *
 *  - which cards exist, their memory, CUDA generation, FP32 TFLOPS, power and list price: the table of the open
 *    @huggingface/tasks package, as the npm mirrors serve it (updated every few days);
 *  - memory bandwidth, tensor TFLOPS and NVLink: Epoch AI's machine-learning hardware table (CC BY).
 *
 * What neither publishes follows from the chip by rule, always on the careful side (comments below). A card without a
 * known bandwidth has no speed estimate and is not offered.
 */
import type { Gpu } from '../planner/hardware';

/** Mirrors of the same published file, tried in order. */
export const SKU_URLS = [
  'https://cdn.jsdelivr.net/npm/@huggingface/tasks/dist/commonjs/hardware-nvidia.js',
  'https://unpkg.com/@huggingface/tasks/dist/commonjs/hardware-nvidia.js',
] as const;
export const SPECS_URL = 'https://epoch.ai/data/ml_hardware.csv';

/** A card as sized and priced here. */
export interface Card {
  gpu: Gpu;
  /** Approximate list price of one card, USD (the package's msrp). */
  priceUsd: number;
  powerW: number;
  year: number;
  /** Proposed when the user names no card (see `proposed`). */
  proposed: boolean;
}

interface Sku {
  name: string;
  memoryGB: number;
  cc: number;
  tflops: number;
  priceUsd: number;
  powerW: number;
  year: number;
}

/** The NVIDIA_SKUS object of the package, read as text (the file is never executed). */
export function parseSkus(source: string): Sku[] {
  const start = source.indexOf('NVIDIA_SKUS = {');
  const out: Sku[] = [];
  if (start < 0) return out;
  for (const m of source.slice(start).matchAll(/^ {4}(?:"([^"\n]+)"|([\w$]+)): \{([^{}]*)\}/gm)) {
    const body = m[3] as string;
    const num = (key: string) => Number((new RegExp(`\\b${key}: ([\\d._]+)`).exec(body)?.[1] ?? '').replace(/_/g, ''));
    const memory = (/\bmemory: \[([^\]]*)\]/.exec(body)?.[1] ?? '').split(',').map(Number);
    const sku = { name: (m[1] ?? m[2]) as string, memoryGB: Math.max(...memory), cc: num('computeCapability'), tflops: num('tflops'), priceUsd: num('msrp'), powerW: num('power'), year: num('releaseYear') };
    if (sku.memoryGB > 0 && sku.cc > 0 && sku.tflops > 0 && sku.priceUsd > 0) out.push(sku);
  }
  return out;
}

/** Rows of a CSV text (RFC 4180: quoted fields may hold commas, quotes and newlines) by column name. */
export function parseCsv(text: string): Record<string, string>[] {
  const rows: string[][] = [[]];
  for (const m of text.matchAll(/("(?:[^"]|"")*"|[^",\r\n]*)(,|\r?\n|$)/g)) {
    const raw = m[1] as string;
    (rows.at(-1) as string[]).push(raw.startsWith('"') ? raw.slice(1, -1).replace(/""/g, '"') : raw);
    if (m[2] !== ',') rows.push([]);
  }
  const [head, ...body] = rows.filter((r) => r.some((c) => c !== ''));
  return body.map((r) => Object.fromEntries((head as string[]).map((h, i) => [h, r[i] ?? ''])));
}

interface Spec {
  tokens: string[];
  memoryGB?: number;
  bandwidthGBs: number;
  bf16?: number;
  fp8?: number;
  fp4?: number;
  linkGBs?: number;
}

const tokens = (name: string) => name.toLowerCase().replace(/\(.*?\)/g, ' ').split(/[^a-z0-9]+/).filter((t) => t && !['nvidia', 'geforce', 'hgx', 'ws', 'max', 'q'].includes(t));

/** Words of a hardware name that say its board or generation, not another product ("Ti" and "Super" do). */
const BOARD = /^(sxm\d?|pc[il]e|nvl|blackwell|ultra|generation|gb|\d+gb|40|80|94)$/;

export function parseSpecs(csv: string): Spec[] {
  const out: Spec[] = [];
  for (const r of parseCsv(csv)) {
    if (r.Manufacturer !== 'NVIDIA') continue;
    const of = (column: string, unit: number) => (Number(r[column]) > 0 ? Number(r[column]) / unit : undefined);
    const bandwidthGBs = of('Memory bandwidth (byte/s)', 1e9);
    if (bandwidthGBs === undefined) continue;
    const spec: Spec = { tokens: tokens(r['Hardware name'] as string), bandwidthGBs };
    const set = (key: 'memoryGB' | 'bf16' | 'fp8' | 'fp4' | 'linkGBs', v: number | undefined) => {
      if (v !== undefined) spec[key] = v;
    };
    set('memoryGB', of('Memory (bytes)', 1e9));
    set('bf16', of('Tensor-FP16/BF16 performance (FLOP/s)', 1e12));
    set('fp8', of('FP8 performance (FLOP/s)', 1e12));
    set('fp4', of('FP4 performance (FLOP/s)', 1e12));
    set('linkGBs', of('Intranode bandwidth (byte/s)', 1e9));
    out.push(spec);
  }
  return out;
}

/** The specs of a card: the fastest board of that product (SXM over PCIe) with about its memory. */
function specOf(sku: Sku, specs: readonly Spec[]): Spec | undefined {
  const want = tokens(sku.name);
  const same = specs.filter(
    (s) => want.every((t, i) => s.tokens[i] === t) && s.tokens.slice(want.length).every((t) => BOARD.test(t)) && (s.memoryGB === undefined || Math.abs(s.memoryGB / sku.memoryGB - 1) < 0.15),
  );
  return same.sort((a, b) => b.bandwidthGBs - a.bandwidthGBs)[0];
}

type Segment = Gpu['segment'];

/** Datacenter boards are a letter and a number (B200, H100, L40s); workstation ones RTX PRO / Ada / A; GeForce the rest. */
export function segmentOf(name: string): Segment | undefined {
  if (/mobile|laptop|sff/i.test(name)) return undefined;
  if (/^[ABHLR]\d+s?$/i.test(name)) return 'datacenter';
  if (/^RTX (PRO |A\d|\d{4} Ada)/i.test(name)) return 'workstation';
  if (/^RTX \d{4}/i.test(name)) return 'consumer';
  return undefined;
}

/** Boards NVIDIA made for China under the export rules: not on sale elsewhere, so never proposed. */
const EXPORT_ONLY = /^([AH]800|H20|L20?|RTX 5880 Ada)$/i;

/** Names as people know them. */
const label = (name: string) => name.replace(/^L40s$/, 'L40S').replace(/ WS$/, '');

const ARCHITECTURE: [number, Gpu['architecture']][] = [
  [12, 'blackwell'],
  [10, 'blackwell'],
  [9, 'hopper'],
  [8.9, 'ada-lovelace'],
  [8, 'ampere'],
];

/** Share of a card's memory CUDA sees: the driver keeps the rest (1.2 to 1.9 % on the cards measured in this project). */
export const VISIBLE_MEMORY = 0.98;

/**
 * Memory the engine can use, GB as sold. Error correction takes 1/16 of it on the GDDR6 datacenter boards (L4, L40S)
 * and on the HBM Blackwell ones, whose tables give the whole stacks (the 192 GB B200 has 180, the 288 GB B300 270);
 * the size of the other cards is already what is left.
 */
function usableGB(sku: Sku, segment: Segment, published: number): number {
  const ecc = (segment === 'datacenter' && sku.cc === 8.9) || (sku.cc >= 10 && sku.cc < 11);
  return ecc ? Math.min(published, (sku.memoryGB * 15) / 16) : published;
}

function toCard(sku: Sku, specs: readonly Spec[], bandwidthGBs: number, segment: Segment): Card {
  const spec = specOf(sku, specs);
  const memoryGB = Math.min(sku.memoryGB, spec?.memoryGB ?? sku.memoryGB);
  const mib = Math.round(usableGB(sku, segment, memoryGB) * 1024 * VISIBLE_MEMORY);
  // HBM boards publish their tensor TFLOPS; on the others they are a fixed multiple of FP32 (tensor cores per SM):
  // BF16 4x (GeForce 2x, halved by NVIDIA), FP8 twice that, FP4 16x on Blackwell.
  const hbm = segment === 'datacenter' && spec?.bf16 !== undefined && [8, 9, 10].includes(Math.floor(sku.cc * 10) / 10);
  const k = segment === 'consumer' ? 2 : 4;
  const bf16 = hbm ? (spec.bf16 as number) : k * sku.tflops;
  const fp8 = sku.cc < 8.9 ? null : hbm ? (spec.fp8 ?? 2 * bf16) : 2 * bf16;
  const fp4 = sku.cc < 10 ? null : hbm ? (spec.fp4 ?? 2 * (fp8 as number)) : 16 * sku.tflops;
  const pcie = sku.cc >= 9 ? 64 : 32;
  const nvlink = segment === 'datacenter' ? spec?.linkGBs : undefined;
  // Professional cards reach each other directly over PCIe; GeForce ones go through the host's memory.
  const direct = segment === 'consumer' ? ({ link: 'pcie-host', gbs: pcie / 2 } as const) : ({ link: 'pcie-p2p', gbs: pcie } as const);
  const fp4Kernels = sku.cc >= 10;
  return {
    gpu: {
      // The compute capability is part of the id: the compatibility matrix reads the generation from it.
      id: `${sku.name.toLowerCase().replace(/[^a-z0-9]+/g, '-')}@${sku.cc.toFixed(1)}`,
      name: label(sku.name),
      segment,
      architecture: (ARCHITECTURE.find(([cc]) => sku.cc >= cc) as [number, Gpu['architecture']])[1],
      cc: sku.cc,
      cudaMiB: { min: mib, max: mib },
      nominalGB: memoryGB,
      totalMiB: mib,
      totalDerived: true,
      bandwidthGBs,
      tflops: { bf16, fp8, fp4 },
      // NVLink figures are totals of both directions.
      linkGBs: nvlink ? nvlink / 2 : direct.gbs,
      link: nvlink ? 'nvlink' : direct.link,
      nvlinkDomain: nvlink ? 8 : 1,
      pcie: direct,
      maxPerServer: segment === 'datacenter' ? 8 : 4,
      formats: { fp8: sku.cc >= 8.9, nvfp4: fp4Kernels, mxfp4: fp4Kernels, mxfp8: fp4Kernels },
    },
    priceUsd: sku.priceUsd,
    powerW: sku.powerW,
    year: sku.year,
    // Proposed: a professional card with FP8 kernels and room for a language model.
    proposed: segment !== 'consumer' && sku.cc >= 8.9 && memoryGB >= 40 && !EXPORT_ONLY.test(sku.name),
  };
}

/** Joins the two tables (module comment), largest memory first. */
export function joinCards(skuSource: string, specsCsv: string): Card[] {
  const skus = parseSkus(skuSource);
  const specs = parseSpecs(specsCsv);
  const known = skus.map((sku) => ({ sku, bandwidth: specOf(sku, specs)?.bandwidthGBs }));
  const out: Card[] = [];
  for (const { sku, bandwidth } of known) {
    const segment = segmentOf(sku.name);
    // The engines need compute capability 8.0 or later for these models; 12.1 (DGX Spark) is a whole computer.
    if (!segment || sku.cc < 8 || sku.cc > 12 || sku.memoryGB < 24) continue;
    // A product missing from the second table takes the bandwidth of its twin: same generation, same memory and the
    // same number of cores (FP32 within 5 %), as the L40S and the L40; the lowest one when there are several.
    const twins = known.filter((o) => o.bandwidth !== undefined && o.sku.cc === sku.cc && o.sku.memoryGB === sku.memoryGB && Math.abs(o.sku.tflops / sku.tflops - 1) < 0.05).map((o) => o.bandwidth as number);
    const gbs = bandwidth ?? (twins.length ? Math.min(...twins) : undefined);
    if (gbs !== undefined) out.push(toCard(sku, specs, gbs, segment));
  }
  return out.sort((a, b) => b.gpu.nominalGB - a.gpu.nominalGB || b.priceUsd - a.priceUsd);
}

/** Reads both tables; throws when either cannot be read or no longer has the expected form. */
export async function liveCards(get: typeof fetch): Promise<Card[]> {
  const text = async (url: string) => {
    const res = await get(url);
    if (!res.ok) throw new Error(`${new URL(url).hostname} returned HTTP ${res.status}`);
    return res.text();
  };
  const [skus, specs] = await Promise.all([text(SKU_URLS[0]).catch(() => text(SKU_URLS[1])), text(SPECS_URL)]);
  const cards = joinCards(skus, specs);
  if (!cards.some((c) => c.proposed)) throw new Error('the GPU tables changed form: no card could be read');
  return cards;
}
