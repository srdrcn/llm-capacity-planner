/**
 * Reads single files out of a zip archive on the web (a Python wheel) with range requests: the directory at its end,
 * then only the files wanted. NVIDIA publishes its kernel measurements inside such a package of 80 MB, of which a card
 * needs about one.
 */
import { inflateRawSync } from 'node:zlib';

export interface Entry {
  name: string;
  method: number;
  compressed: number;
  at: number;
}

export interface Archive {
  entries: Entry[];
  read(entry: Entry): Promise<Buffer>;
}

const END = 0x06054b50;
const FILE = 0x02014b50;
const END_BYTES = 22;
const LOCAL_BYTES = 30;
/** The end record may be followed by a comment of 64 KiB. */
const TAIL = 65_535 + END_BYTES;

export async function openArchive(get: typeof fetch, url: string, size: number): Promise<Archive> {
  const range = async (from: number, to: number) => {
    const res = await get(url, { headers: { range: `bytes=${from}-${to}` } });
    if (res.status !== 206) throw new Error(`${new URL(url).hostname} answered ${res.status} to a part of the file`);
    return Buffer.from(await res.arrayBuffer());
  };
  const tail = await range(Math.max(0, size - TAIL), size - 1);
  let end = tail.length - END_BYTES;
  while (end >= 0 && tail.readUInt32LE(end) !== END) end--;
  if (end < 0) throw new Error('not a zip archive');
  const bytes = tail.readUInt32LE(end + 12);
  const from = tail.readUInt32LE(end + 16);
  const start = size - tail.length;
  const directory = from >= start ? tail.subarray(from - start, from - start + bytes) : await range(from, from + bytes - 1);
  const entries: Entry[] = [];
  for (let p = 0; p + 46 <= directory.length && directory.readUInt32LE(p) === FILE; ) {
    const [name, extra, comment] = [28, 30, 32].map((o) => directory.readUInt16LE(p + o)) as [number, number, number];
    entries.push({ name: directory.toString('utf8', p + 46, p + 46 + name), method: directory.readUInt16LE(p + 10), compressed: directory.readUInt32LE(p + 20), at: directory.readUInt32LE(p + 42) });
    p += 46 + name + extra + comment;
  }
  return {
    entries,
    async read(e) {
      // The local header repeats the name and may carry a longer extra field than the directory: read with some room.
      const room = LOCAL_BYTES + Buffer.byteLength(e.name) + 1024;
      const part = await range(e.at, Math.min(size, e.at + room + e.compressed) - 1);
      const data = LOCAL_BYTES + part.readUInt16LE(26) + part.readUInt16LE(28);
      const raw = part.subarray(data, data + e.compressed);
      return e.method === 0 ? raw : inflateRawSync(raw);
    },
  };
}
