/** NVIDIA's measurements as AISim's sites give them: the revision, the list of files, the tables and the cards' descriptions. */
import { readdirSync, readFileSync } from 'node:fs';
import path from 'node:path';
import { cardUrl, listUrl, PIN_URL, tableUrl } from '../../src/kernels/package';
import type { Page } from './live';

/** The description of a card as AISim has it (systems/b200_sxm.yaml), cut to what is read. */
export const B200 = `data_dir: data/b200_sxm # relative to systems_dir
gpu:
  mem_bw: 7700000000000 # 7.7TB/s
  mem_bw_empirical_scaling_factor: 0.8
  bfloat16_tc_flops: 2250000000000000 # 2250TFLOPS
  fp8_tc_flops: 4500000000000000 # 4500TFLOPS
  fp4_tc_flops: 9000000000000000 # 9000TFLOPS
  power: 1000  # Watt
  sm_version: 100

node:
  num_gpus_per_node: 8
`;

const TABLES = path.join('test', 'fixtures', 'kernels');
const KIND: Record<string, string> = { gemm: 'gemm', moe: 'moe', gdn: 'linear_attention', custom_allreduce: 'comm', msa_context_module: 'msa', msa_generation_module: 'msa' };

/** The place of a table in the dataset. */
export const placeOf = (table: string, version = '0.24.0', system = 'b200_sxm', engine = 'vllm'): string => `data/op-latency/${system}/${KIND[table] ?? 'attention'}/${engine}/${version}/${table}_perf.parquet`;

/** The tables of the B200 at their places in the dataset, as the engine `version` measured them. */
export function b200Files(version = '0.24.0', system = 'b200_sxm'): Record<string, Buffer> {
  const tables = readdirSync(TABLES).flatMap((f) => /^(\w+)_perf\.parquet$/.exec(f)?.[1] ?? []);
  return Object.fromEntries(tables.map((t) => [placeOf(t, version, system), readFileSync(path.join(TABLES, `${t}_perf.parquet`))]));
}

/** A state of the dataset by a digit of its revision. */
export const revisionOf = (digit: string): string => digit.repeat(40);

/** The pages of AISim with `files` at `revision` (of 2 January 2027), and the descriptions of `cards`. */
export function aisim(files: Record<string, Buffer | string>, cards: Record<string, string> = { b200_sxm: B200 }, revision = revisionOf('9')): Record<string, Page> {
  return {
    [PIN_URL]: JSON.stringify({ repo_id: 'ai-dynamo/aisim-data', revision }),
    [listUrl(revision)]: JSON.stringify({ lastModified: '2027-01-02T03:04:05.000Z', siblings: ['README.md', ...Object.keys(files)].map((rfilename) => ({ rfilename })) }),
    ...Object.fromEntries(Object.entries(files).map(([f, content]) => [tableUrl(revision, f), () => new Response(new Uint8Array(Buffer.from(content)))])),
    ...Object.fromEntries(Object.entries(cards).map(([system, yaml]) => [cardUrl(system), yaml])),
  };
}
