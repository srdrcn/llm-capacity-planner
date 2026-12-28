import { readFileSync } from 'node:fs';
import { defineConfig } from 'vitest/config';

const pkg = JSON.parse(readFileSync(new URL('./package.json', import.meta.url), 'utf8')) as { name: string; version: string };

/**
 * Unit tests, all in Node. Coverage (V8) is gated at 100 % of src/: `npm run test:coverage`.
 * The fixtures are read relative to the repository root, so tests run from there.
 */
export default defineConfig({
  // The same compile-time constants as the bundle (scripts/cli-name.mjs).
  define: { __CLI_NAME__: JSON.stringify(pkg.name), __CLI_VERSION__: JSON.stringify(pkg.version), __SOURCE_HASH__: JSON.stringify('test') },
  test: {
    environment: 'node',
    include: ['test/**/*.test.ts'],
    // The pack of the catalog models, once for all of them.
    globalSetup: ['test/helpers/pack.ts'],
    testTimeout: 30_000,
    // Dates in reports are written in local time: the same zone on every machine (a Linux container runs in UTC).
    env: { TZ: 'UTC' },
    coverage: {
      provider: 'v8',
      include: ['src/**/*.ts'],
      // The entries only wire the process and the network into src/cli and src/web; src/page/ui draws what the modules
      // of src/page say, and is tried in a browser (test/e2e/page.e2e.test.ts).
      exclude: ['src/**/*.d.ts', 'src/main.ts', 'src/server.ts', 'src/page/ui/**'],
      reporter: ['text-summary', 'html', 'json-summary'],
      reportsDirectory: 'coverage',
      thresholds: { statements: 100, branches: 100, functions: 100, lines: 100 },
    },
  },
});
