/**
 * Reads NVIDIA's kernel measurements from the latest AIConfigurator package on PyPI and fits them (tables.ts), so that
 * new cards, kernels and engine versions arrive by themselves. Only the files of the cards asked for are fetched.
 */
import type { Gpu } from '../planner/hardware';
import { fitAttention, fitExperts, fitLinear, fitModule, fitRecurrent, fitReduce, joinModule, readTable, type CardKernels, type Rates, type Table } from './tables';
import { openArchive, type Archive, type Entry } from './wheel';

export const PACKAGE_URL = 'https://pypi.org/pypi/aiconfigurator-core/json';

export interface Kernels {
  /** Version of the package, and the day it was published. */
  version: string;
  published: string;
  cards: CardKernels[];
}

/** The wheel of a release. */
export interface Release {
  version: string;
  published: string;
  url: string;
  size: number;
}

interface PackagePage {
  info: { version: string };
  urls: { packagetype: string; url: string; size: number; upload_time: string }[];
}

/** The latest release published. */
export async function latestRelease(get: typeof fetch): Promise<Release> {
  const res = await get(PACKAGE_URL);
  if (!res.ok) throw new Error(`pypi.org returned HTTP ${res.status}`);
  const { info, urls } = (await res.json()) as PackagePage;
  const wheel = urls.find((u) => u.packagetype === 'bdist_wheel');
  if (!wheel) throw new Error('the measurements are not published as a wheel any more');
  return { version: info.version, published: wheel.upload_time.slice(0, 10), url: wheel.url, size: wheel.size };
}

const version = (v: string) => v.split('.').map((p) => (/^\d+$/.test(p) ? Number(p) : 0));
/** Above 0 when version `a` is newer than `b`. */
export const newer = (a: string, b: string): number => {
  const [x, y] = [version(a), version(b)];
  for (let i = 0; i < Math.max(x.length, y.length); i++) if ((x[i] ?? 0) !== (y[i] ?? 0)) return (x[i] ?? 0) - (y[i] ?? 0);
  return 0;
};

/** "…/data/h100_sxm/gemm/vllm/0.24.0/gemm_perf.parquet" → the latest version of each table of a card. */
function tablesOf(archive: Archive, system: string): Map<string, Entry> {
  const out = new Map<string, { version: string; entry: Entry }>();
  for (const entry of archive.entries) {
    const m = /\/data\/([^/]+)\/[^/]+\/vllm\/([^/]+)\/(\w+)_perf\.parquet$/.exec(entry.name);
    if (!m || m[1] !== system) continue;
    const [, , at, table] = m as unknown as [string, string, string, string];
    const known = out.get(table);
    if (!known || newer(at, known.version) > 0) out.set(table, { version: at, entry });
  }
  return new Map([...out].map(([table, { entry }]) => [table, entry]));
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

async function fitCard(s: System, open: (table: string) => Promise<Table | undefined>, names: readonly string[]): Promise<CardKernels | undefined> {
  const { rates } = s;
  const [linear, write, read, reduce] = [await open('gemm'), await open('generation_attention'), await open('context_attention'), await open('custom_allreduce')];
  if (!linear || !write || !read) return undefined;
  const experts = await open('moe');
  const recurrent = await open('gdn');
  const out: CardKernels = {
    ...s,
    linear: fitLinear(linear, rates),
    experts: experts ? fitExperts(experts, rates) : {},
    write: fitAttention(write, rates, true),
    read: fitAttention(read, rates, false),
    reduce: reduce ? fitReduce(reduce) : [],
    modules: [],
  };
  const r = recurrent && fitRecurrent(recurrent);
  if (r) out.recurrent = r;
  for (const name of names) {
    const kind = /^(\w+)_generation_module$/.exec(name)?.[1];
    const halves = kind === undefined ? [] : [await open(name), await open(`${kind}_context_module`)];
    if (halves[0]?.has('architecture') && halves[1]) out.modules.push(...joinModule(kind as string, fitModule(halves[0], true), fitModule(halves[1], false)));
  }
  return out;
}

/** The kernels of the cards measured, for the cards given (module comment). Throws when the package cannot be read. */
export async function readKernels(get: typeof fetch, gpus: readonly Pick<Gpu, 'name' | 'cc' | 'bandwidthGBs'>[], release?: Release): Promise<Kernels> {
  const { url, size, ...named } = release ?? (await latestRelease(get));
  const archive = await openArchive(get, url, size);
  const systems = await Promise.all(
    archive.entries.flatMap((e) => {
      const system = /\/systems\/(\w+)\.yaml$/.exec(e.name)?.[1];
      if (system === undefined || !tablesOf(archive, system).has('gemm')) return [];
      return [archive.read(e).then((yaml) => ({ system, ...described(yaml.toString('utf8')) }))];
    }),
  );
  const known = systems.filter((s): s is System => 'rates' in s);
  const wanted = new Set(gpus.flatMap((g) => measuredFor(g, known) ?? []));
  const cards: CardKernels[] = [];
  // One card after the other, so that only one table is in memory at a time.
  for (const s of wanted) {
    const tables = tablesOf(archive, s.system);
    const open = async (table: string) => {
      const entry = tables.get(table);
      return entry && readTable(await archive.read(entry));
    };
    const card = await fitCard(s, open, [...tables.keys()]);
    if (card) cards.push(card);
  }
  if (cards.length === 0) throw new Error('the measurements changed form: no card could be read');
  return { ...named, cards };
}
