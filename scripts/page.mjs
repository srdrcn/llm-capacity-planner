// The page of the web service as one file: its script (src/page) and its styles are written into src/web/index.html.
import { build } from 'esbuild';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { root } from './cli-name.mjs';

export async function pageHtml() {
  const at = (...p) => path.join(root, 'src', 'page', 'ui', ...p);
  const { outputFiles } = await build({ entryPoints: { page: at('main.ts'), style: at('page.css') }, outdir: root, write: false, bundle: true, minify: true, format: 'iife', target: ['es2023', 'chrome111', 'firefox115', 'safari16.4'], charset: 'utf8', legalComments: 'none', logLevel: 'warning' });
  const text = (end) => outputFiles.find((f) => f.path.endsWith(end)).text.trim();
  // Functions, so that nothing in the code is taken for a pattern of `replace`.
  return readFileSync(path.join(root, 'src', 'web', 'index.html'), 'utf8').replace('/* page.css */', () => text('.css')).replace('/* page.js */', () => text('.js'));
}
