// The step times and the record of the calculation the web service starts with (scripts/dev/kernels-entry.ts); development only.
//   npm run dev:kernels
import { spawnSync } from 'node:child_process';
import { build } from 'esbuild';
import path from 'node:path';
import { define } from '../cli-name.mjs';

const root = path.resolve(import.meta.dirname, '..', '..');
const outfile = path.join(root, 'out/cli/kernels.mjs');
await build({ entryPoints: [path.join(root, 'scripts/dev/kernels-entry.ts')], outfile, bundle: true, platform: 'node', target: 'node22', format: 'esm', logLevel: 'warning', packages: 'external', define });
// Node's fetch honours HTTPS_PROXY only with NODE_USE_ENV_PROXY=1, set before Node starts.
process.exit(spawnSync(process.execPath, [outfile], { stdio: 'inherit', cwd: root, env: { NODE_USE_ENV_PROXY: '1', ...process.env } }).status ?? 1);
