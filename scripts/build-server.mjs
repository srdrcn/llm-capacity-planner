// Bundles the web service (src/server.ts) into out/server/: server.mjs with the page in it, and the planner in a chunk of
// its own that only the computing thread loads. Models and cards are read live: no list of them goes with it.
//   npm run build:server          -> out/server/server.mjs
//   npm run serve                 -> build, then start it (PORT, default 8080)
import { build } from 'esbuild';
import { spawnSync } from 'node:child_process';
import { mkdirSync, readdirSync, readFileSync, rmSync } from 'node:fs';
import path from 'node:path';
import { define, root } from './cli-name.mjs';

const outdir = process.env.OUT_DIR ? path.resolve(process.env.OUT_DIR) : path.join(root, 'out', 'server');
mkdirSync(outdir, { recursive: true });
// Chunks carry a hash in their name: the ones of an earlier build go.
for (const f of readdirSync(outdir)) if (/^(service|chunk)-\w+\.mjs(\.map)?$/.test(f)) rmSync(path.join(outdir, f));
const outfile = path.join(outdir, 'server.mjs');
/** The ready-made reports are the command's: the service never prints them, and they are more than half of the bundle. */
const withoutReports = {
  name: 'without-reports',
  setup: (b) => {
    b.onLoad({ filter: /[\\/]data[\\/]report\.json$/ }, () => ({ contents: '{}', loader: 'json' }));
  },
};
/** The page as one file: its script (src/page) and its styles are written into src/web/index.html. */
const onePage = {
  name: 'one-page',
  setup: (b) => {
    b.onLoad({ filter: /[\\/]web[\\/]index\.html$/ }, async ({ path: file }) => {
      const at = (...p) => path.join(root, 'src', 'page', 'ui', ...p);
      const { outputFiles } = await build({ entryPoints: { page: at('main.ts'), style: at('page.css') }, outdir: outdir, write: false, bundle: true, minify: true, format: 'iife', target: ['es2023', 'chrome111', 'firefox115', 'safari16.4'], charset: 'utf8', legalComments: 'none', logLevel: 'warning' });
      const text = (end) => outputFiles.find((f) => f.path.endsWith(end)).text.trim();
      return { contents: readFileSync(file, 'utf8').replace('/* page.css */', () => text('.css')).replace('/* page.js */', () => text('.js')), loader: 'text' };
    });
  },
};
await build({
  entryPoints: [path.join(root, 'src', 'server.ts')],
  outdir,
  outExtension: { '.js': '.mjs' },
  splitting: true,
  plugins: [withoutReports, onePage],
  bundle: true,
  platform: 'node',
  target: 'node22',
  format: 'esm',
  sourcemap: 'linked',
  logLevel: 'warning',
  define,
});
console.log(`built ${path.relative(root, outfile)}`);
if (process.argv.includes('--run')) process.exitCode = spawnSync(process.execPath, ['--enable-source-maps', outfile], { stdio: 'inherit' }).status ?? 1;
