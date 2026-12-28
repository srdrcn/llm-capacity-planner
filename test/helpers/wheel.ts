/** A Python wheel (a zip archive) in memory, and a site that hands out parts of it as PyPI's does. */
import { readdirSync, readFileSync } from 'node:fs';
import path from 'node:path';
import { deflateRawSync } from 'node:zlib';
import { PACKAGE_URL } from '../../src/kernels/package';

export interface ZipOptions {
  /** Kept as they are, not packed. */
  stored?: boolean;
  /** Text behind the directory. */
  comment?: string;
  /** Bytes the local headers carry beyond those of the directory. */
  extra?: number;
}

export function zip(files: Record<string, Buffer | string>, { stored = false, comment = '', extra = 0 }: ZipOptions = {}): Buffer {
  const parts: Buffer[] = [];
  const directory: Buffer[] = [];
  let at = 0;
  for (const [name, content] of Object.entries(files)) {
    const plain = Buffer.from(content);
    const data = stored ? plain : deflateRawSync(plain);
    const local = Buffer.alloc(30 + name.length + extra);
    local.writeUInt32LE(0x04034b50, 0);
    local.writeUInt16LE(stored ? 0 : 8, 8);
    local.writeUInt32LE(data.length, 18);
    local.writeUInt32LE(plain.length, 22);
    local.writeUInt16LE(name.length, 26);
    local.writeUInt16LE(extra, 28);
    local.write(name, 30);
    const entry = Buffer.alloc(46 + name.length);
    entry.writeUInt32LE(0x02014b50, 0);
    entry.writeUInt16LE(stored ? 0 : 8, 10);
    entry.writeUInt32LE(data.length, 20);
    entry.writeUInt32LE(plain.length, 24);
    entry.writeUInt16LE(name.length, 28);
    entry.writeUInt32LE(at, 42);
    entry.write(name, 46);
    parts.push(local, data);
    directory.push(entry);
    at += local.length + data.length;
  }
  const entries = Buffer.concat(directory);
  const end = Buffer.alloc(22 + comment.length);
  end.writeUInt32LE(0x06054b50, 0);
  end.writeUInt16LE(directory.length, 10);
  end.writeUInt32LE(entries.length, 12);
  end.writeUInt32LE(at, 16);
  end.writeUInt16LE(comment.length, 20);
  end.write(comment, 22);
  return Buffer.concat([...parts, entries, end]);
}

/** Answers requests for a part of `file` with that part; `seen` gets their sizes. */
export const parts = (file: Buffer, seen: number[] = []): typeof fetch =>
  ((_url: string, init?: RequestInit) => {
    const [, from, to] = /bytes=(\d+)-(\d+)/.exec(new Headers(init?.headers).get('range') ?? '') as unknown as [string, string, string];
    const part = file.subarray(Number(from), Number(to) + 1);
    seen.push(part.length);
    return Promise.resolve(new Response(new Uint8Array(part), { status: 206 }));
  }) as unknown as typeof fetch;

/** The description of a card as the package has it (systems/b200_sxm.yaml), cut to what is read. */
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

/** The tables of the B200 at their places in the package, as the engine `version` measured them. */
export function b200Files(version = '0.24.0', system = 'b200_sxm'): Record<string, Buffer> {
  return Object.fromEntries(
    readdirSync(TABLES)
      .filter((f) => f.endsWith('_perf.parquet'))
      .map((f) => [`aiconfigurator_core/systems/data/${system}/${KIND[f.replace('_perf.parquet', '')] ?? 'attention'}/vllm/${version}/${f}`, readFileSync(path.join(TABLES, f))]),
  );
}

export const WHEEL_URL = 'https://files.pythonhosted.org/packages/aiconfigurator_core-9.9.9-py3-none-any.whl';

/** PyPI with one release of the package, holding `files`. */
export function pypi(files: Record<string, Buffer | string>, version = '9.9.9', seen: number[] = []): typeof fetch {
  const wheel = zip(files);
  const page = { info: { version }, urls: [{ packagetype: 'sdist', url: 'https://files.pythonhosted.org/x.tar.gz', size: 1, upload_time: '2027-01-01T00:00:00' }, { packagetype: 'bdist_wheel', url: WHEEL_URL, size: wheel.length, upload_time: '2027-01-02T03:04:05' }] };
  const part = parts(wheel, seen);
  return ((url: string, init?: RequestInit) => (url === PACKAGE_URL ? Promise.resolve(Response.json(page)) : url === WHEEL_URL ? part(url, init) : Promise.reject(new Error(`no answer from ${url}`)))) as unknown as typeof fetch;
}
