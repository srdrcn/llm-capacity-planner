/**
 * Reads NVIDIA's kernel measurements from the dataset its simulator AISim works with and fits them (tables.ts), so that
 * new cards, kernels and engine versions arrive by themselves. Only the files of the cards asked for are fetched.
 */
import type { Gpu } from '../planner/hardware';
import { fitAttention, fitExperts, fitLinear, fitModule, fitRecurrent, fitReduce, joinModule, readTable, type CardKernels, type Rates, type Table } from './tables';

/** AISim's own files: the revision of the dataset it is tested with, and what each card does on paper. */
const AISIM = 'https://raw.githubusercontent.com/ai-dynamo/aisimulate/main/python/aisim/src/aisim_core';
const DATASET = 'ai-dynamo/aisim-data';
export const PIN_URL = `${AISIM}/data/op_latency_pin.json`;
export const cardUrl = (system: string): string => `${AISIM}/systems/${system}.yaml`;
export const listUrl = (revision: string): string => `https://huggingface.co/api/datasets/${DATASET}/revision/${revision}`;
export const tableUrl = (revision: string, file: string): string => `https://huggingface.co/datasets/${DATASET}/resolve/${revision}/${file}`;

export interface Kernels {
  /** The newest engine version measured. */
  engine: string;
  /** The state of the dataset, and the day it is of. */
  revision: string;
  published: string;
  cards: CardKernels[];
}

/** A state of the dataset with its files. */
export interface Release {
  revision: string;
  published: string;
  files: string[];
}

/** Asks for a file; a site that has had enough of us for the moment says for how many seconds, and is asked once more. */
async function ask(get: typeof fetch, url: string): Promise<Response> {
  let res = await get(url);
  if (res.status === 429) {
    const seconds = Number(/\bt=(\d+)/.exec(res.headers.get('ratelimit') ?? '')?.[1] ?? res.headers.get('retry-after') ?? 60);
    await new Promise((done) => setTimeout(done, Math.min(seconds || 0, 300) * 1000));
    res = await get(url);
  }
  if (!res.ok) throw new Error(`${new URL(url).hostname} returned HTTP ${res.status}`);
  return res;
}

/** The revision AISim works with now. */
export async function currentRevision(get: typeof fetch): Promise<string> {
  const { revision } = (await (await ask(get, PIN_URL)).json()) as { revision?: unknown };
  if (typeof revision !== 'string' || !/^[0-9a-f]{40}$/.test(revision)) throw new Error('AISim no longer names the revision of its measurements');
  return revision;
}

export async function readRelease(get: typeof fetch, revision: string): Promise<Release> {
  const { lastModified, siblings } = (await (await ask(get, listUrl(revision))).json()) as { lastModified: string; siblings: { rfilename: string }[] };
  return { revision, published: lastModified.slice(0, 10), files: siblings.map((f) => f.rfilename) };
}

const version = (v: string) => v.split('.').map((p) => (/^\d+$/.test(p) ? Number(p) : 0));
/** Above 0 when version `a` is newer than `b`. */
export const newer = (a: string, b: string): number => {
  const [x, y] = [version(a), version(b)];
  for (let i = 0; i < Math.max(x.length, y.length); i++) if ((x[i] ?? 0) !== (y[i] ?? 0)) return (x[i] ?? 0) - (y[i] ?? 0);
  return 0;
};

interface Entry {
  version: string;
  file: string;
}

/** "data/op-latency/h100_sxm/gemm/vllm/0.32.0/gemm_perf.parquet" → by card and table, its versions with the latest first. */
function tablesOf(files: readonly string[]): Map<string, Map<string, Entry[]>> {
  const out = new Map<string, Map<string, Entry[]>>();
  for (const file of files) {
    const m = /^data\/op-latency\/(\w+)\/\w+\/vllm\/([^/]+)\/(\w+)_perf\.parquet$/.exec(file);
    if (!m) continue;
    const [, system, at, table] = m as unknown as [string, string, string, string];
    const own = out.get(system) ?? new Map<string, Entry[]>();
    out.set(system, own);
    own.set(table, [...(own.get(table) ?? []), { version: at, file }].sort((a, b) => newer(b.version, a.version)));
  }
  return out;
}

/** The numbers of a card's description ("mem_bw: 3350000000000 # 3350GB/s"). */
function described(yaml: string): Pick<CardKernels, 'sm' | 'rates' | 'perServer'> | undefined {
  const of = (key: string) => {
    const v = new RegExp(`^\\s+${key}:\\s*([\\d.e+]+)`, 'm').exec(yaml)?.[1];
    return v === undefined ? undefined : Number(v);
  };
  const [sm, bandwidth, bf16] = [of('sm_version'), of('mem_bw'), of('bfloat16_tc_flops')];
  if (!sm || !bandwidth || !bf16) return undefined;
  const fp8 = of('fp8_tc_flops') ?? bf16;
  const perServer = of('num_gpus_per_node');
  return { sm, ...(perServer ? { perServer } : {}), rates: { bandwidth, bf16, fp8, fp4: of('fp4_tc_flops') ?? fp8 } };
}

const words = (name: string) => name.toLowerCase().split(/[^a-z0-9]+/).filter(Boolean);

/** Whether a system is this very card ("rtx_pro_6000_server" is the RTX PRO 6000, not its Max-Q). */
export const isCard = (system: string, name: string) => {
  const [s, n] = [words(system), words(name)];
  return n.length <= s.length && n.every((w, i) => s[i] === w);
};

/**
 * The measured card a card's speed is taken from: itself, else the one of its generation with the nearest memory
 * bandwidth.
 */
export function measuredFor<T extends { system: string; sm: number; rates: Pick<Rates, 'bandwidth'> }>(gpu: Pick<Gpu, 'name' | 'cc' | 'bandwidthGBs'>, systems: readonly T[]): T | undefined {
  const own = systems.find((s) => isCard(s.system, gpu.name));
  if (own) return own;
  const generation = (sm: number) => Math.abs(Math.floor(sm / 10) - Math.floor(gpu.cc));
  const far = (s: T) => Math.abs(Math.log(s.rates.bandwidth / (gpu.bandwidthGBs * 1e9)));
  return systems.filter((s) => generation(s.sm) === 0).sort((a, b) => far(a) - far(b))[0];
}

type System = Pick<CardKernels, 'system' | 'sm' | 'rates' | 'perServer'>;

/** Numbers of cards a model is split over whose exchange has to be known. */
const SPLITS = [2, 4, 8];

/** `open` reads a table: its latest version, or the one so many before it. */
async function fitCard(s: System, open: (table: string, before?: number) => Promise<Table | undefined>, names: readonly string[]): Promise<CardKernels | undefined> {
  const { rates } = s;
  const [linear, write, read] = [await open('gemm'), await open('generation_attention'), await open('context_attention')];
  if (!linear || !write || !read) return undefined;
  const experts = await open('moe');
  const recurrent = await open('gdn');
  const out: CardKernels = {
    ...s,
    linear: fitLinear(linear, rates),
    experts: experts ? fitExperts(experts, rates) : {},
    write: fitAttention(write, rates, true),
    read: fitAttention(read, rates, false),
    reduce: [],
    modules: [],
  };
  // A version may leave out a number of cards an older one had (the L40S two, with 0.32).
  for (let before = 0; !SPLITS.every((n) => out.reduce.some((r) => r.gpus === n)); before++) {
    const table = await open('custom_allreduce', before);
    if (!table) break;
    out.reduce.push(...fitReduce(table).filter((r) => !out.reduce.some((known) => known.gpus === r.gpus)));
  }
  out.reduce.sort((a, b) => a.gpus - b.gpus);
  const r = recurrent && fitRecurrent(recurrent);
  if (r) out.recurrent = r;
  for (const name of names) {
    const kind = /^(\w+)_generation_module$/.exec(name)?.[1];
    const halves = kind === undefined ? [] : [await open(name), await open(`${kind}_context_module`)];
    if (halves[0]?.has('architecture') && halves[1]) out.modules.push(...joinModule(kind as string, fitModule(halves[0], true), fitModule(halves[1], false)));
  }
  return out;
}

/** The kernels of the cards measured, for the cards given (module comment). Throws when the dataset cannot be read. */
export async function readKernels(get: typeof fetch, gpus: readonly Pick<Gpu, 'name' | 'cc' | 'bandwidthGBs'>[], release?: Release): Promise<Kernels> {
  const { revision, published, files } = release ?? (await readRelease(get, await currentRevision(get)));
  const all = tablesOf(files);
  const systems = await Promise.all(
    [...all].flatMap(([system, tables]) => {
      if (!tables.has('gemm')) return [];
      // A card that is not described is left out.
      return [get(cardUrl(system)).then(async (res) => ({ system, ...(res.ok ? described(await res.text()) : undefined) }))];
    }),
  );
  const known = systems.filter((s): s is System => 'rates' in s);
  const wanted = new Set(gpus.flatMap((g) => measuredFor(g, known) ?? []));
  const cards: CardKernels[] = [];
  let engine = '0';
  // One card after the other, so that only one table is in memory at a time.
  for (const s of wanted) {
    const tables = all.get(s.system) as Map<string, Entry[]>;
    const open = async (table: string, before = 0) => {
      const entry = tables.get(table)?.[before];
      if (!entry) return undefined;
      const read = await readTable(Buffer.from(await (await ask(get, tableUrl(revision, entry.file))).arrayBuffer()));
      if (newer(entry.version, engine) > 0) engine = entry.version;
      return read;
    };
    const card = await fitCard(s, open, [...tables.keys()]);
    if (card) cards.push(card);
  }
  if (cards.length === 0) throw new Error('the measurements changed form: no card could be read');
  return { engine, revision, published, cards };
}
