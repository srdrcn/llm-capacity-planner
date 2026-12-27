/**
 * The models proposed on the page, found live: what people download now among the open models of the last year, by
 * size. Nothing is kept in this repository; the rules are below, and a new model appears by itself.
 */
import { nameOf } from '../hub/modelscope';
import { firstAnswer, type FoundModel, type ModelSource } from './sources';

export const SIZES = ['small', 'medium', 'large'] as const;
export type Size = (typeof SIZES)[number];

/** Billions of parameters of each size: one GPU, one large GPU, several GPUs. */
const RANGE: Record<Size, [number, number]> = { small: [6, 20], medium: [20, 100], large: [100, 800] };

/** Licences that allow commercial use without conditions on who uses it. */
const OPEN = new Set(['apache-2.0', 'mit']);

/** Not a model to talk to, a converted copy of one, or one with its safety training removed. */
const EXCLUDED =
  /fp8|bf16|fp16|int[48]|nvfp4|mxfp[48]|awq|gptq|bnb|exl\d|autoround|[48]-?bits?|w[48]a\d|(^|[-_.])(base|embedding|reranker|rerank|reward|guard|ocr|asr|tts|audio|image|edit|omni|abliterated|uncensored|heretic|math|prover|distill)([-_.\d]|$)/i;

const YEAR_MS = 365 * 24 * 60 * 60 * 1000;
const PER_SIZE = 4;
/** Below this many downloads a month a model is not offered to someone who has no preference. */
const MIN_POPULARITY = 5000;

export interface Suggestions {
  source: string;
  readAt: string;
  sizes: Record<Size, FoundModel[]>;
}

/** The parameters a name declares ("35B" of "Qwen4-35B-A3B"): listings count packed 4-bit weights as fewer. */
export function paramsOf(m: Pick<FoundModel, 'id' | 'paramsB'>): number | undefined {
  const named = /(?:^|[-_])(\d+(?:\.\d+)?)(b|t)(?=[-_.]|$)/i.exec(nameOf(m.id));
  if (named) return Number(named[1]) * (named[2] === 't' ? 1000 : 1);
  return m.paramsB;
}

/** The most downloaded open models of each size, one per name. */
export function pick(models: readonly FoundModel[], now: number): Suggestions['sizes'] {
  const seen = new Set<string>();
  const good = [...models]
    .sort((a, b) => b.popularity - a.popularity)
    .filter((m) => {
      const name = nameOf(m.id);
      if (seen.has(name) || !OPEN.has(m.license) || EXCLUDED.test(name) || m.popularity < MIN_POPULARITY || !(now - Date.parse(m.createdAt) < YEAR_MS)) return false;
      seen.add(name);
      return true;
    });
  const of = (size: Size) =>
    good
      .flatMap((m) => {
        const paramsB = paramsOf(m);
        return paramsB !== undefined && paramsB >= RANGE[size][0] && paramsB < RANGE[size][1] ? [{ ...m, paramsB }] : [];
      })
      .slice(0, PER_SIZE);
  return { small: of('small'), medium: of('medium'), large: of('large') };
}

/** Reads the listings (text models and those that also see images: most new ones) and picks. */
export async function suggest(sources: readonly ModelSource[], now: number = Date.now()): Promise<Suggestions> {
  const read = async (s: ModelSource) => {
    const pages = (['text-generation', 'image-text-to-text'] as const).flatMap((task) => [
      { task, sort: 'default' as const, page: 1 },
      { task, sort: 'downloads' as const, page: 1 },
      { task, sort: 'downloads' as const, page: 2 },
    ]);
    return pick((await Promise.all(pages.map((q) => s.list({ ...q, limit: 50 })))).flat(), now);
  };
  const found = await firstAnswer(sources, read, (sizes) => SIZES.some((s) => sizes[s].length > 0));
  if (!found) throw new Error('no model listing had a usable model');
  return { source: found.source.name, readAt: new Date(now).toISOString(), sizes: found.value };
}

/** Models matching what the user types, most downloaded first. */
export async function search(sources: readonly ModelSource[], words: string): Promise<{ source: string; models: FoundModel[] }> {
  const found = await firstAnswer(sources, (s) => s.list({ search: words, limit: 20 }), (m) => m.length > 0);
  if (!found) return { source: (sources[0] as ModelSource).name, models: [] };
  return {
    source: found.source.name,
    models: found.value.map((m) => {
      const paramsB = paramsOf(m);
      return paramsB === undefined ? m : { ...m, paramsB };
    }),
  };
}
