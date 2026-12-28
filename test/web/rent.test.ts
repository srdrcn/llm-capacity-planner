import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { rentals, rentsOf } from '../../src/web/rent';

const RENTS = readFileSync('test/fixtures/cards/rents.csv', 'utf8');
const head = 'gpu_slug,date,billing_type,reservation_months,min_price,max_price,median_price,provider_median_price,provider_count,offering_count';

describe('rentsOf', () => {
  const rents = rentsOf(RENTS);

  it('the newest price of a card without a contract: the cheapest and the one of the middle provider', () => {
    expect(rents.get('nvidia-h100')).toEqual({ low: 2.02, usual: 3.72, clouds: 51 });
    expect(rents.get('nvidia-b200')).toEqual({ low: 3.69, usual: 8.5, clouds: 34 });
  });

  it('a card nobody has offered for weeks has none', () => {
    expect(RENTS).toContain('nvidia-rtx-5880-ada,2026-10-12,ON_DEMAND');
    expect(rents.has('nvidia-rtx-5880-ada')).toBe(false);
  });

  it('rows without a price or a date are left out, in whatever order they come', () => {
    const rows = ['nvidia-a,2026-12-21,ON_DEMAND,,1,3,2,2,5,9', 'nvidia-a,2026-12-14,ON_DEMAND,,9,9,9,9,1,1', 'nvidia-b,2026-12-21,ON_DEMAND,,,,,,0,0', 'nvidia-c,,ON_DEMAND,,1,1,1,1,1,1', ',2026-12-21,ON_DEMAND,,1,1,1,1,1,1', 'nvidia-d,2026-12-21,SPOT,,1,1,1,1,1,1'];
    expect([...rentsOf([head, ...rows].join('\n'))]).toEqual([['nvidia-a', { low: 1, usual: 2, clouds: 5 }]]);
    expect(rentsOf('<!doctype html>').size).toBe(0);
    expect(rentsOf('gpu_slug,min_price,billing_type,provider_count\nnvidia-a,1,ON_DEMAND,2').size).toBe(0);
  });
});

describe('rentals', () => {
  const site = (res: () => Response | Promise<Response>) => (() => Promise.resolve().then(res)) as unknown as typeof fetch;

  it('finds a card by its name; the older workstation ones carry their family in it', async () => {
    const rent = await rentals(site(() => new Response(RENTS)));
    expect(rent((name) => name === 'nvidia-h100')).toEqual({ low: 2.02, usual: 3.72, clouds: 51 });
    expect(rent((name) => name === 'nvidia-rtx-a6000')).toMatchObject({ clouds: 17 });
    expect(rent((name) => name.includes('mi300x'))).toBeUndefined();
  });

  it('nothing is found when the prices cannot be read', async () => {
    for (const res of [() => new Response('', { status: 403 }), () => Promise.reject(new Error('no network'))]) expect((await rentals(site(res)))(() => true)).toBeUndefined();
  });
});
