/**
 * The pack of the catalog models for the tests (data/models, packed by scripts/pack-models.mjs). Packing the 93 repos
 * takes half a minute: it is made once, before any test (vitest.config.ts), and kept in the system's temp folder, keyed
 * by this checkout, the last change to data/models and the packer itself (never out/, which the end-to-end test rebuilds
 * while other test files run).
 */
import { createHash } from 'node:crypto';
import { existsSync, readdirSync, readFileSync, renameSync, statSync, writeFileSync } from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { packModels } from '../../scripts/pack-models.mjs';

/** Newest modification time under a folder (as scripts/build.mjs decides to repack). */
function newest(dir: string): number {
  let t = statSync(dir).mtimeMs;
  for (const e of readdirSync(dir, { withFileTypes: true })) t = Math.max(t, e.isDirectory() ? newest(path.join(dir, e.name)) : statSync(path.join(dir, e.name)).mtimeMs);
  return t;
}

/** The pack, kept or made now. */
export function catalogPack(): Uint8Array {
  const models = path.join('data', 'models');
  const key = createHash('sha256')
    .update(`${path.resolve(models)}|${Math.round(newest(models))}|`)
    .update(readFileSync(path.join('scripts', 'pack-models.mjs')))
    .digest('hex')
    .slice(0, 16);
  const kept = path.join(os.tmpdir(), `catalog-models-test-${key}.pack`);
  if (existsSync(kept)) return readFileSync(kept);
  const { pack } = packModels(models);
  // Written next to the target and renamed: whoever reads at the same time never reads half a file.
  const tmp = `${kept}.${process.pid}.tmp`;
  writeFileSync(tmp, pack);
  renameSync(tmp, kept);
  return pack;
}

/**
 * Vitest's global setup. Left to the tests, those that start together would each make the pack: on a slow machine that
 * takes longer than a test may.
 */
export default function setup(): void {
  catalogPack();
}
