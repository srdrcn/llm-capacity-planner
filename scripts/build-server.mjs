// Bundles the web service (src/server.ts) into one ES module. Models and cards are read live: no data goes with it.
//   npm run build:server          -> out/server.mjs
//   npm run serve                 -> build, then start it (PORT, default 8080)
import { build } from 'esbuild';
import { spawnSync } from 'node:child_process';
import { mkdirSync } from 'node:fs';
import path from 'node:path';
import { define, root } from './cli-name.mjs';

const outDir = process.env.OUT_DIR ? path.resolve(process.env.OUT_DIR) : path.join(root, 'out');
mkdirSync(outDir, { recursive: true });
const outfile = path.join(outDir, 'server.mjs');
await build({
  entryPoints: [path.join(root, 'src', 'server.ts')],
  outfile,
  bundle: true,
  platform: 'node',
  target: 'node22',
  format: 'esm',
  sourcemap: 'linked',
  logLevel: 'warning',
  loader: { '.html': 'text' },
  define,
});
console.log(`built ${path.relative(root, outfile)}`);
if (process.argv.includes('--run')) process.exitCode = spawnSync(process.execPath, ['--enable-source-maps', outfile], { stdio: 'inherit' }).status ?? 1;
