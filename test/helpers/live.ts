/** The outside world of the web service in tests: the cards of the fixtures, and hubs as sources of models. */
import { readFileSync } from 'node:fs';
import kernelsJson from '../../data/kernels.json';
import type { Kernels } from '../../src/kernels/package';
import { joinCards, MORE_SPECS_URL, parseTables, SKU_URLS, SPECS_URL, type Card } from '../../src/web/cards';
import { ENGINE_URL, kindsUrl } from '../../src/web/live';
import { RENTS_URL } from '../../src/web/rent';
import type { ModelSource } from '../../src/web/sources';
import { fakeHub, HUB, type FakeRepo } from '../cli/fixtures';

const text = (file: string) => readFileSync(`test/fixtures/cards/${file}`, 'utf8');

/** The cards of the fixtures, as the service lists them. */
export const CARDS: Card[] = joinCards(text('skus.txt'), text('specs.csv'), parseTables(text('tables.html')));
export const cardNamed = (name: string): Card => CARDS.find((c) => c.gpu.name === name) as Card;

/** The measurements the service starts with. */
export const KERNELS = kernelsJson as unknown as Kernels;

/** A hub with these repos as a source of models. */
export function sourceOf(repos: Record<string, FakeRepo>, over: Partial<ModelSource> = {}): ModelSource {
  return {
    id: 'huggingface',
    name: 'Hub',
    baseUrl: HUB,
    fetch: fakeHub(repos),
    env: {},
    locate: (repo) => Promise.resolve(repo in repos ? repo : undefined),
    list: () => Promise.resolve([]),
    page: (repo) => `${HUB}/${repo}`,
    ...over,
  };
}

/** A page of the outside world: its text, a page of its own for each visit, or an Error where nobody answers. */
export type Page = string | Error | ((init?: RequestInit) => Response | Promise<Response>);

/** The cards, their prices and the engine's release as their sites give them, and `pages` by address; the rest is not found. */
export function outside(pages: Record<string, Page | undefined> = {}, seen: string[] = []): typeof fetch {
  const all: Record<string, Page | undefined> = {
    [SKU_URLS[0]]: text('skus.txt'),
    [SPECS_URL]: text('specs.csv'),
    [MORE_SPECS_URL]: text('tables.html'),
    [RENTS_URL]: text('rents.csv'),
    [ENGINE_URL]: '{"info":{"version":"9.9.9"}}',
    [kindsUrl('9.9.9')]: '_TEXT = {\n    "Qwen3ForCausalLM": ("qwen3", "Qwen3ForCausalLM"),\n}\n_OLD = {\n    "GoneForCausalLM": "0.9.9",\n}\n',
    ...pages,
  };
  return (async (input: string, init?: RequestInit) => {
    const url = String(input);
    seen.push(url);
    const page = all[url];
    if (page instanceof Error) throw page;
    if (typeof page === 'function') return page(init);
    return page === undefined ? new Response('', { status: 404 }) : new Response(page);
  }) as unknown as typeof fetch;
}
