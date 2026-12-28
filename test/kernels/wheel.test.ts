import { randomBytes } from 'node:crypto';
import { describe, expect, it } from 'vitest';
import { openArchive, type Archive } from '../../src/kernels/wheel';
import { parts, zip, type ZipOptions } from '../helpers/wheel';

const URL = 'https://files.test/a.whl';
const open = (files: Record<string, Buffer | string>, o?: ZipOptions, seen?: number[]) => {
  const file = zip(files, o);
  return openArchive(parts(file, seen), URL, file.length);
};
const textOf = async (a: Archive, name: string) => (await a.read(a.entries.find((e) => e.name === name)!)).toString('utf8');

describe('openArchive', () => {
  it('reads packed and plain files, behind longer local headers and before a comment', async () => {
    const files = { 'a/one.txt': 'one '.repeat(500), 'b.txt': 'two' };
    for (const o of [{}, { stored: true }, { comment: 'made by hand', extra: 40 }]) {
      const a = await open(files, o);
      expect(a.entries.map((e) => e.name)).toEqual(['a/one.txt', 'b.txt']);
      expect(await textOf(a, 'a/one.txt')).toBe(files['a/one.txt']);
      expect(await textOf(a, 'b.txt')).toBe('two');
    }
  });

  it('fetches a directory that begins before the end of the file read first, and only the files asked for', async () => {
    const big = randomBytes(300_000);
    const files = Object.fromEntries([['big.bin', big] as const, ...Array.from({ length: 1500 }, (_, i) => [`folder/with/a/long/name/for/each/of/them/${i}.txt`, `text ${i}`] as const)]);
    const seen: number[] = [];
    const a = await open(files, {}, seen);
    expect(a.entries).toHaveLength(1501);
    expect(seen).toHaveLength(2);
    expect(await textOf(a, 'folder/with/a/long/name/for/each/of/them/1234.txt')).toBe('text 1234');
    expect(seen[2]).toBeLessThan(1500);
    expect((await a.read(a.entries[0]!)).equals(big)).toBe(true);
  });

  it('says when the site gives no parts, or the file is no archive', async () => {
    await expect(openArchive((() => Promise.resolve(new Response('all of it'))) as unknown as typeof fetch, URL, 9)).rejects.toThrow('files.test answered 200 to a part of the file');
    const text = Buffer.from('nothing of the kind '.repeat(10));
    await expect(openArchive(parts(text), URL, text.length)).rejects.toThrow('not a zip archive');
  });
});
