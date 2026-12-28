/**
 * A usage record of the visitor's own (a gateway's or a provider's export, CSV or JSON), read in the browser and never
 * sent anywhere: how often each person asks in the busiest hour, how long questions and answers are, and how much of a
 * question had been read before. Columns are known by their names, whatever wrote the file.
 */
import { parseCsv } from '../web/csv';
import type { State } from './state';

type Row = Record<string, unknown>;

/** What was found in a record. */
export interface Usage {
  requests: number;
  people?: number;
  /** Hours from the first request to the last. */
  hours?: number;
  own: State['own'];
}

/** Rows of a file: a JSON list, JSON lines, or a table with a header. */
function rowsOf(text: string): Row[] {
  const t = text.trim();
  const objects = (v: unknown): Row[] => (Array.isArray(v) ? v.filter((x): x is Row => typeof x === 'object' && x !== null) : []);
  if (t.startsWith('[')) return objects(JSON.parse(t));
  if (t.startsWith('{')) {
    const lines = t.split('\n').filter((line) => line.trim() !== '');
    try {
      return objects(lines.map((line) => JSON.parse(line) as unknown));
    } catch {
      // One object over several lines: the list is somewhere in it.
      return Object.values(JSON.parse(t) as Row).map(objects).sort((a, b) => b.length - a.length)[0] ?? [];
    }
  }
  const table = t.replace(/^sep=.*\n/, '');
  const head = table.split('\n', 1)[0] as string;
  const by = ([',', ';', '\t'] as const).map((c) => [c, head.split(c).length] as const).sort((a, b) => b[1] - a[1])[0] as readonly [',' | ';' | '\t', number];
  return parseCsv(table, by[0]);
}

/** Nested values by their path: { usage: { input_tokens: 5 } } has "usage.input_tokens". */
function flat(row: Row, prefix = '', out: Row = {}): Row {
  for (const [k, v] of Object.entries(row)) {
    if (typeof v === 'object' && v !== null && !Array.isArray(v)) flat(v as Row, `${prefix}${k}.`, out);
    else out[prefix + k] = v;
  }
  return out;
}

const NAMES = {
  time: /(^|[._ ])(timestamp|time|date|created(_?at)?|start_?time|request_?time|created_?time)$/i,
  prompt: /(^|[._ ])(prompt|input|context)_?tokens?(_total)?$/i,
  answer: /(^|[._ ])(completion|output|generated)_?tokens?(_total)?$/i,
  cached: /(^|[._ ])(cached|cached_input|input_cached|cache_read|cache_read_input|cache_hit)_?tokens?$/i,
  /** Read before and written to the cache now: some exports count both apart from the question itself. */
  stored: /(^|[._ ])cache_creation(_input)?_?tokens?$/i,
  person: /(^|[._ ])(user(_?id|_?name)?|end_?user|customer(_?id)?|email|account(_?id)?|(api_?)?key(_?id|_?name|_?alias)?)$/i,
};

/** Milliseconds of a time written as a date, or as seconds or milliseconds since 1970. */
function timeOf(v: unknown): number {
  const n = Number(v);
  if (typeof v !== 'boolean' && v !== null && v !== '' && Number.isFinite(n)) return n > 1e14 ? n / 1000 : n > 1e11 ? n : n * 1000;
  return typeof v === 'string' ? Date.parse(v) : Number.NaN;
}

const HOUR_MS = 3_600_000;

/** Reads a record; undefined when no column says how long questions and answers are. */
export function usageOf(text: string): Usage | undefined {
  let rows: Row[];
  try {
    rows = rowsOf(text).map((r) => flat(r));
  } catch {
    return undefined;
  }
  const columns = new Set(rows.slice(0, 200).flatMap(Object.keys));
  const column = (name: RegExp) => [...columns].find((c) => name.test(c));
  const [prompt, answer] = [column(NAMES.prompt), column(NAMES.answer)];
  if (prompt === undefined || answer === undefined) return undefined;
  const [time, cached, stored, person] = [column(NAMES.time), column(NAMES.cached), column(NAMES.stored), column(NAMES.person)];
  const amount = (r: Row, c: string | undefined) => (c === undefined ? 0 : Math.max(0, Number(r[c]) || 0));
  const good = rows.flatMap((r) => {
    const [read, before, now] = [amount(r, prompt), amount(r, cached), amount(r, stored)];
    // Where the cached part is counted apart (cache_read_input_tokens), the question is all of it together.
    const whole = cached !== undefined && /cache_read/i.test(cached) ? read + before + now : Math.max(read, before);
    const written = amount(r, answer);
    return whole > 0 && written > 0 ? [{ whole, before, written, at: time === undefined ? Number.NaN : timeOf(r[time]), who: person === undefined ? undefined : String(r[person] ?? '') }] : [];
  });
  if (good.length === 0) return undefined;
  const mean = (f: (g: (typeof good)[number]) => number) => good.reduce((a, g) => a + f(g), 0) / good.length;
  const spread = (f: (g: (typeof good)[number]) => number) => {
    const m = mean(f);
    return Number((Math.sqrt(mean((g) => (f(g) - m) ** 2)) / m).toFixed(2));
  };
  const [question, reply] = [mean((g) => g.whole), mean((g) => g.written)];
  const longest = good.map((g) => g.whole + g.written).sort((a, b) => a - b)[Math.ceil(0.999 * good.length) - 1] as number;
  const own: State['own'] = {
    prompt: Math.round(question),
    answer: Math.max(2, Math.round(reply)),
    promptSpread: spread((g) => g.whole),
    answerSpread: spread((g) => g.written),
    longest: Math.max(1000, Math.ceil((longest * 1.1) / 1000) * 1000),
    ...(cached === undefined ? {} : { cached: Number(Math.min(0.99, mean((g) => g.before) / question).toFixed(3)) }),
  };
  const times = good.map((g) => g.at).filter(Number.isFinite).sort((a, b) => a - b);
  const names = new Set(good.map((g) => g.who).filter(Boolean));
  const usage: Usage = { requests: good.length, own, ...(names.size > 0 ? { people: names.size } : {}) };
  if (times.length < 2) return usage;
  usage.hours = ((times.at(-1) as number) - (times[0] as number)) / HOUR_MS;
  // The busiest hour, wherever it begins.
  let busiest = 0;
  for (let first = 0, last = 0; last < times.length; last++) {
    while ((times[last] as number) - (times[first] as number) >= HOUR_MS) first++;
    busiest = Math.max(busiest, last - first + 1);
  }
  if (names.size > 0) own.perHour = Number((busiest / names.size).toPrecision(3));
  return usage;
}
