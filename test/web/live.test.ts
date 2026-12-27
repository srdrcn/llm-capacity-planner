import { readFileSync } from 'node:fs';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { SKU_URLS, SPECS_URL } from '../../src/web/cards';
import { ENGINE_URL, liveData, refreshed } from '../../src/web/live';
import type { HubClient } from '../../src/hub/client';
import type { ModelSource } from '../../src/web/sources';
import type { SpeedPoint } from '../../src/web/speed';
import { useLearnedSpeed } from '../../src/planner/calibration';

const speed = vi.hoisted(() => ({ points: [] as unknown[], reads: 0 }));
vi.mock('../../src/web/speed', () => ({
  // Asks for a file, as the real one: with the token of the site.
  livePoints: async (_get: unknown, hub: HubClient) => {
    speed.reads++;
    await hub.json('a/Chat-9B', 'config.json', 'main');
    return speed.points;
  },
  crossPoints: () => Promise.resolve([]),
  learn: (p: SpeedPoint[]) => ({ check: { accepted: false, points: p.length, models: [], before: 0, after: 0, slower: 0 } }),
}));
afterEach(() => useLearnedSpeed(undefined));

const HOUR = 3600_000;

describe('refreshed', () => {
  it('shares a reading, keeps it for its time, then reads again', async () => {
    let now = 0;
    let n = 0;
    const r = refreshed(() => Promise.resolve(++n), 100, () => now);
    expect(r.peek()).toBeUndefined();
    expect(await Promise.all([r.get(), r.get()])).toEqual([1, 1]);
    expect(r.peek()).toEqual({ value: 1, readAt: '1970-01-01T00:00:00.000Z' });
    now = 99;
    expect(await r.get()).toBe(1);
    now = 100;
    expect(r.peek()).toBeUndefined();
    expect(await r.get()).toBe(2);
  });

  it('gives the failure, not the old value, and asks again next time', async () => {
    let now = 0;
    let fail = false;
    const r = refreshed(() => (fail ? Promise.reject(new Error('down')) : Promise.resolve('ok')), 100, () => now);
    await r.get();
    now = 200;
    fail = true;
    await expect(r.get()).rejects.toThrow('down');
    fail = false;
    expect(await r.get()).toBe('ok');
    // The clock of the machine when none is given.
    expect(await refreshed(() => Promise.resolve(1), 10).get()).toBe(1);
  });
});

describe('liveData', () => {
  const source: ModelSource = {
    id: 'modelscope',
    name: 'S',
    baseUrl: 'https://s.test',
    fetch,
    env: { HF_TOKEN: 't' },
    locate: () => Promise.resolve(undefined),
    list: () => Promise.resolve([{ id: 'a/Chat-9B', license: 'mit', createdAt: '1969-12-31', popularity: 9999 }]),
    page: (r) => r,
  };
  let engine: () => Promise<Response>;
  const get = ((url: string) => {
    if (url === ENGINE_URL) return engine();
    return Promise.resolve(new Response(readFileSync(url === SPECS_URL ? 'test/fixtures/cards/specs.csv' : 'test/fixtures/cards/skus.txt', 'utf8')));
  }) as unknown as typeof fetch;

  it('reads cards, suggestions and the engine release', async () => {
    let now = 0;
    engine = () => Promise.resolve(new Response('{"info":{"version":"1.2.3"}}'));
    const live = liveData(get, [source], (s) => s.fetch, () => now);
    expect((await live.cards.get()).length).toBeGreaterThan(5);
    expect((await live.suggestions.get()).sizes.small[0]).toMatchObject({ id: 'a/Chat-9B' });
    expect(await live.engine.get()).toBe('1.2.3');
    // A release that cannot be read is asked again within the hour.
    now = 24 * HOUR;
    engine = () => Promise.resolve(new Response('', { status: 500 }));
    expect(await live.engine.get()).toBeUndefined();
    now += HOUR;
    engine = () => Promise.reject(new Error('no route'));
    expect(await live.engine.get()).toBeUndefined();
    expect(SKU_URLS).toHaveLength(2);
    expect(liveData(get, [source], (s) => s.fetch).cards.peek()).toBeUndefined();
  });

  it('keeps the last speed values learned, with their date, when the measurements stop answering', async () => {
    let now = 0;
    const tokens: (string | null)[] = [];
    const files = ((_url: string, init?: RequestInit) => {
      tokens.push(new Headers(init?.headers).get('authorization'));
      return Promise.resolve(new Response('{}'));
    }) as typeof fetch;
    const live = liveData(get, [source, source], () => files, () => now);
    speed.points = [];
    expect(await live.speed.get()).toBeUndefined();
    now = HOUR;
    speed.points = [{}];
    expect(await live.speed.get()).toMatchObject({ points: 1, learnedAt: '1970-01-01T01:00:00.000Z' });
    expect(new Set(tokens)).toEqual(new Set(['Bearer t']));
    // Fresh values are not asked for again the same day.
    const { reads } = speed;
    now += 23 * HOUR;
    speed.points = [];
    expect(await live.speed.get()).toMatchObject({ points: 1 });
    expect(speed.reads).toBe(reads);
    now += HOUR;
    expect(await live.speed.get()).toMatchObject({ points: 1, learnedAt: '1970-01-01T01:00:00.000Z' });
    speed.points = [{}, {}];
    now += HOUR;
    expect(await live.speed.get()).toMatchObject({ points: 2, learnedAt: '1970-01-02T02:00:00.000Z' });
  });
});
