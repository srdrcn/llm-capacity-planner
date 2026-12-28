// Writes data/kernels.json (NVIDIA's kernel measurements condensed to coefficients, src/kernels) and data/accuracy.json
// (how far the calculation is from servers other people measured, src/web/check.ts):   npm run dev:kernels
// The web service renews both by itself while it runs; these are the ones it starts with.
import { writeFileSync } from 'node:fs';
import { cachedFetch, defaultCacheDir } from '../../src/cli/http-cache';
import { findHfToken } from '../../src/cli/hf-token';
import { readKernels } from '../../src/kernels/package';
import { liveCards } from '../../src/web/cards';
import { bySite, measuredCases, missesOf } from '../../src/web/check';
import { hubOf } from '../../src/web/model';
import { modelSources } from '../../src/web/sources';

const gpus = (await liveCards(fetch)).map((c) => c.gpu);
const kernels = await readKernels(fetch, gpus);
/** Six digits hold more than a measurement does. */
const text = JSON.stringify(kernels, (_key, v: unknown) => (typeof v === 'number' ? Number(v.toPrecision(6)) : v));
writeFileSync('data/kernels.json', `${text}\n`);
console.log(`data/kernels.json: vLLM ${kernels.engine}, ${kernels.revision.slice(0, 10)} of ${kernels.published}, ${kernels.cards.map((c) => c.system).join(', ')}`);

const sources = modelSources(fetch, { ...process.env, HF_TOKEN: findHfToken({ env: process.env }) });
const cases = measuredCases({
  get: fetch,
  gpus,
  hubFor: async (repo) => {
    for (const s of sources) {
      const id = await s.locate(repo).catch(() => undefined);
      if (id !== undefined) return { hub: hubOf(s, cachedFetch(s.fetch, { dir: defaultCacheDir() })), repo: id };
    }
    return undefined;
  },
});
const misses = [];
for await (const some of cases) misses.push(...missesOf(some, kernels.cards));
const accuracy = bySite(misses, new Date().toISOString().slice(0, 10));
writeFileSync('data/accuracy.json', `${JSON.stringify(accuracy, null, 2)}\n`);
console.table(accuracy.map(({ page: _, ...a }) => a));
