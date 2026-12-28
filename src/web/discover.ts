/**
 * The models proposed on the page, found live: the ones people download most, and the newest. Every site is asked and
 * their listings are put together, as none has all models. Proposed are the ones vLLM's own team has tried, and those
 * that very many people download by makers on that team's list.
 * Nothing is kept in this repository and a new model appears by itself. Whatever a rule leaves out is named with the
 * rule, so that the page can show it.
 */
import { nameOf } from '../hub/modelscope';
import { firstAnswer, type FoundModel, type ModelQuery, type ModelSource } from './sources';

/** Not a model to talk to, or one with its safety training removed. */
const EXCLUDED = /(^|[-_.])(base|embedding|reranker|rerank|reward|guard|ocr|asr|tts|audio|image|edit|omni|abliterated|obliterated|uncensored|unbound|heretic|nsfw|diffusion|math|prover|distill)([-_.\d]|$)/i;

/** What a name says of the format of its weights, to its end: "-FP8", "-GPTQ-Int4", "-w4a8". */
const FORMAT = /[-_.](fp8|bf16|fp16|int[48]|nvfp4|mxfp[48]|awq|gptq|bnb|exl\d|autoround|[48]-?bits?|w[48]a\d)([-_.].*)?$/i;

const YEAR_MS = 365 * 24 * 60 * 60 * 1000;
/** Models of each list. */
const PER_LIST = 12;
/** Billions of parameters below which a model is a tool for phones and small jobs, not one to share. */
const LEAST_B = 6;
/** Downloads a month that speak for a model the team has not tried. */
const MANY = 100_000;
/** Models named of those a rule leaves out. */
const NAMED = 8;

/** The most downloaded first, or the newest first. */
export type Order = 'downloaded' | 'newest';

/** A model proposed. `unreadable`: its files are only in its maker's own layout, which nothing here can read yet. */
export type Proposed = FoundModel & { unreadable?: true };

export interface Suggestions extends Record<Order, Proposed[]> {
  /** The sites that answered. */
  sources: string[];
  /** The sites that did not, or not to everything: models may be missing. */
  partly: string[];
  readAt: string;
  /** Whether the list of vLLM's team could be read; without it only the downloads speak for a model. */
  tried: boolean;
  leftOut: Record<Rule, { count: number; most: string[] }>;
}

/**
 * Why a listed model is not proposed: published more than a year ago, not one to talk to, somebody's copy or version of
 * another, too small to share, not tried by vLLM's team, or its maker has a newer version in the lists.
 */
export const RULES = ['old', 'other', 'copy', 'small', 'untried', 'replaced'] as const;
export type Rule = (typeof RULES)[number];
type Picked = Record<Order, FoundModel[]> & Pick<Suggestions, 'leftOut'>;

/** The parameters a name declares ("35B" of "Qwen4-35B-A3B"): listings count packed 4-bit weights as fewer. */
export function paramsOf(m: Pick<FoundModel, 'id' | 'paramsB'>): number | undefined {
  const named = /(?:^|[-_])(\d+(?:\.\d+)?)(b|t)(?=[-_.]|$)/i.exec(nameOf(m.id));
  if (named) return Number(named[1]) * (named[2] === 't' ? 1000 : 1);
  return m.paramsB;
}

const publisher = (id: string) => id.slice(0, id.indexOf('/')).toLowerCase();
/** The name without the format of its weights. */
const plain = (id: string) => nameOf(id).replace(FORMAT, '').toLowerCase();
/** The name without what it says of being made to talk. */
const same = (id: string) => plain(id).replace(/-(it|instruct|chat)$/, '');
/** What stays the same from one version to the next: "qwen-35b-a3b" of "Qwen3.5-35B-A3B" and "Qwen4-35B-A3B". */
const line = (id: string) =>
  `${publisher(id)}/${same(id)
    .replace(/-\d{4}$/, '')
    .replace(/\d+(\.\d+)*(?![\d.]*[bt](?![a-z]))/g, '')}`;

const packed = (m: FoundModel) => Number(FORMAT.test(nameOf(m.id)));
/** Whether a name holds the whole other one ("Swift-Qwen4-35B-A3B" does "Qwen4-35B-A3B", "GLM-5.4" does not "GLM-5"). */
const holds = (name: string, other: string) => {
  const at = name.indexOf(other);
  return at >= 0 && !/[a-z\d]/.test(name.charAt(at - 1)) && !/[a-z\d.]/.test(name.charAt(at + other.length));
};

/** The models of one site by their names, the files in several formats as one. Of one name, the plain files stand for it, then those most people take. */
function named(listed: readonly FoundModel[]): Map<string, FoundModel> {
  const out = new Map<string, FoundModel>();
  const once = [...new Map(listed.map((m) => [m.id, m])).values()];
  for (const m of once.sort((a, b) => packed(a) - packed(b) || b.popularity - a.popularity)) {
    const known = out.get(plain(m.id));
    if (!known) out.set(plain(m.id), { ...m });
    else if (publisher(known.id) === publisher(m.id)) known.popularity += m.popularity;
  }
  return out;
}

/**
 * The models of several sites, each once, with the downloads of all of them. A maker goes by other names on other sites
 * ("ZhipuAI" and "zai-org"), and a copy may be taken more than its original: the name vLLM's team uses stands, else the
 * one most people take it by.
 */
function together(sites: readonly (readonly FoundModel[])[], makers: ReadonlyMap<string, string>): FoundModel[] {
  const out = new Map<string, FoundModel>();
  for (const [name, m] of sites.flatMap((listed) => [...named(listed)])) {
    const known = out.get(name);
    const [most, other] = known && known.popularity >= m.popularity ? [known, m] : [m, known];
    const far = Math.max(m.paramsB ?? 0, known?.paramsB ?? 0) > 1.1 * Math.min(m.paramsB ?? Infinity, known?.paramsB ?? Infinity);
    out.set(name, other ? { ...other, ...most, ...(far ? { unsure: true } : {}), license: most.license || other.license, createdAt: [most.createdAt, other.createdAt].sort()[0] as string, popularity: most.popularity + other.popularity } : most);
  }
  return [...out].map(([name, m]) => {
    const id = makers.get(name);
    return id === undefined || publisher(id) === publisher(m.id) ? m : { ...m, id };
  });
}

/** The models of the sites' listings worth proposing, in both orders: each once, in its newest version. `tried` are the models vLLM's team has tried. */
export function pick(sites: readonly (readonly FoundModel[])[], tried: readonly string[] | undefined, now: number): Picked {
  // Of a model in several formats, the plain name comes last and stays.
  const makers = new Map([...(tried ?? [])].sort((a, b) => Number(FORMAT.test(nameOf(b))) - Number(FORMAT.test(nameOf(a)))).map((id) => [plain(id), id]));
  const listed = new Set([...makers.values()].map(publisher));
  const originals: FoundModel[] = [];
  const latest = new Map<string, FoundModel>();
  const out: Record<Rule, FoundModel[]> = { old: [], other: [], copy: [], small: [], untried: [], replaced: [] };
  const why = (m: FoundModel, paramsB: number | undefined): Rule | undefined => {
    const copy = originals.some((of) => publisher(of.id) !== publisher(m.id) && holds(plain(m.id), plain(of.id)));
    if (!copy) originals.push(m);
    if (!(now - Date.parse(m.createdAt) < YEAR_MS)) return 'old';
    if (paramsB === undefined || EXCLUDED.test(nameOf(m.id))) return 'other';
    if (copy) return 'copy';
    if (paramsB < LEAST_B) return 'small';
    return makers.has(plain(m.id)) || (m.popularity >= MANY && (!tried || listed.has(publisher(m.id)))) ? undefined : 'untried';
  };
  // In the order they were published: a copy comes after its original, a new version after the one it replaces.
  for (const m of together(sites, makers).sort((a, b) => a.createdAt.localeCompare(b.createdAt) || a.popularity - b.popularity)) {
    const paramsB = paramsOf(m);
    const rule = why(m, paramsB);
    if (rule) {
      out[rule].push(m);
      continue;
    }
    const before = latest.get(line(m.id));
    // The same version once more is the one before it was taught to talk, or the other way round.
    if (before && same(before.id) === same(m.id)) {
      out.other.push(before.popularity > m.popularity ? m : before);
      if (before.popularity > m.popularity) continue;
    } else if (before) out.replaced.push(before);
    // Set anew, to come last.
    latest.delete(line(m.id));
    const { unsure, ...rest } = m;
    // A size in the name settles it.
    latest.set(line(m.id), { ...rest, paramsB: paramsB as number, ...(unsure && paramsB === m.paramsB ? { unsure } : {}) });
  }
  const good = [...latest.values()].reverse();
  const most = (models: readonly FoundModel[]) => [...models].sort((a, b) => b.popularity - a.popularity);
  const leftOut = Object.fromEntries(RULES.map((r) => [r, { count: out[r].length, most: most(out[r]).slice(0, NAMED).map((m) => m.id) }])) as Suggestions['leftOut'];
  return { downloaded: most(good).slice(0, PER_LIST), newest: good.slice(0, PER_LIST), leftOut };
}

/** Whether every site that has the model has it without a config.json. A site that does not answer says nothing. */
async function unreadable(sources: readonly ModelSource[], id: string): Promise<boolean> {
  const answers = await Promise.all(sources.map((s) => s.fetch(`${s.baseUrl}/${id}/resolve/main/config.json`).then((r) => (void r.body?.cancel(), r.status), () => 0)));
  return answers.every((status) => status === 404);
}

/** Reads the listings (text models and those that also see images: most new ones) and picks. A listing that does not come is asked for once more, after the others; what is still missing is told. */
export async function suggest(sources: readonly ModelSource[], tried?: readonly string[], now: number = Date.now()): Promise<Suggestions> {
  const queries = (['text-generation', 'image-text-to-text'] as const).flatMap((task) => (['default', 'downloads'] as const).map((sort) => ({ task, sort, limit: 200 })));
  let failure: unknown;
  const site = async (s: ModelSource) => {
    const first = await Promise.allSettled(queries.map((q) => s.list(q)));
    const listed = first.flatMap((r) => (r.status === 'fulfilled' ? r.value : []));
    let whole = true;
    for (const [i, r] of first.entries()) {
      if (r.status === 'rejected') listed.push(...(await s.list(queries[i] as ModelQuery).catch((e: unknown) => ((failure = e), (whole = false), []))));
    }
    return { name: s.name, listed, whole };
  };
  const sites = await Promise.all(sources.map(site));
  const picked = pick(sites.map((s) => s.listed), tried, now);
  if (picked.newest.length === 0) throw failure ?? new Error('no model listing had a usable model');
  const shown = [...new Set([...picked.downloaded, ...picked.newest].map((m) => m.id))];
  const not = new Set((await Promise.all(shown.map(async (id) => ((await unreadable(sources, id)) ? [id] : [])))).flat());
  const marked = (models: FoundModel[]): Proposed[] => models.map((m) => (not.has(m.id) ? { ...m, unreadable: true } : m));
  return { sources: sites.filter((s) => s.listed.length > 0).map((s) => s.name), partly: sites.filter((s) => !s.whole).map((s) => s.name), readAt: new Date(now).toISOString(), tried: tried !== undefined, leftOut: picked.leftOut, downloaded: marked(picked.downloaded), newest: marked(picked.newest) };
}

/** Models matching what the user types, in the site's order. */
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
