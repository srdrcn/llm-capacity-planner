/**
 * A usage record of the visitor's own (what a gateway or a provider exports, CSV or JSON), read in the browser and never
 * sent anywhere: how long questions and answers are, how much of a question had been read before, and how many requests
 * come in the busiest hour. Columns are known by the words in their names, whatever wrote the file. Some exports have a
 * row for each request, others sum up a minute, an hour or a day: those need the number of requests too.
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
  /** Requests of everybody in the busiest hour. */
  busiest?: number;
  own: State['own'];
}

/** Why a file says nothing: no column with the lengths, or sums without the number of requests in them. */
export type NoUsage = 'unknown' | 'summed';

const isObject = (v: unknown): v is Row => typeof v === 'object' && v !== null && !Array.isArray(v);

/** The value a JSON text holds; undefined for any other text. */
function json(text: string): unknown {
  try {
    return JSON.parse(text);
  } catch {
    return undefined;
  }
}

/** "cacheReadTokens", "Cache Read Tokens" and "cache-read-tokens" as "cache_read_tokens". */
const snake = (name: string) =>
  name
    .trim()
    .replace(/([a-z\d])([A-Z])/g, '$1_$2')
    .replace(/[\s-]+/g, '_')
    .toLowerCase();

/** Values by their path: { usage: { inputTokens: 5 } } has "usage.input_tokens". Exports to a table write inner objects as JSON. */
function flat(row: Row, prefix = '', out: Row = {}): Row {
  for (const [k, v] of Object.entries(row)) {
    const name = prefix + snake(k);
    const inner = typeof v === 'string' && name.includes('usage') && v.startsWith('{') ? json(v) : v;
    if (isObject(inner)) flat(inner, `${name}.`, out);
    else out[name] = v;
  }
  return out;
}

type Length = 'prompt' | 'fresh' | 'answer' | 'cached' | 'stored' | 'total';
/** Words of columns that count tokens but are not what was asked or answered, or not a count at all. */
const OTHER = /^(reasoning|thinking|audio|image|video|text|tool|search|predict\w*|accepted|rejected|cost|price|spend|usd|max|min|limit|per|rate|seconds?|latency|time|budget|remaining)$/;

/** What a column counts: a question (`fresh`: only the part not read before), an answer, what was read before or kept for later, or all of it. */
function lengthOf(name: string): Length | undefined {
  const words = name.split(/[._]/);
  const has = (...some: string[]) => some.some((w) => words.includes(w));
  if (!has('token', 'tokens', 'usage') || words.some((w) => OTHER.test(w))) return undefined;
  if (has('uncached') || (has('no') && has('cache'))) return 'fresh';
  if (has('cache', 'cached')) return has('write', 'creation', 'created', 'ephemeral') ? 'stored' : 'cached';
  if (has('prompt', 'input', 'context')) return 'prompt';
  if (has('completion', 'output', 'generated', 'generation')) return 'answer';
  return has('total') ? 'total' : undefined;
}

/** When a request came, or when the time its row sums up began and ended; the better names first. */
const TIME = [/(^|[._])(start_time|starting_at|request_time|timestamp|time)$/, /(^|[._])(created(_at|_time)?|(usage_)?date)(_utc)?$/];
const END = [/(^|[._])(end_time|ending_at)$/];
const COUNT = /(^|[._])((num|n|number_of|api|model|total)_)*(requests|calls|(request|call)_count)$/;
const PERSON = /(^|[._])(end_user|user|customer|email|account)(_(id|name|email|uuid))?$/;
/** A key may belong to a person or to a program: only when nobody is named. */
const KEY = /(^|\.)(api_|virtual_)?key(_(id|name|alias|hash))?$/;

/** The rows of a JSON value: the innermost objects that say how long something was, each with what those around it say (when it was). */
function rowsIn(v: unknown, around: Row = {}): Row[] {
  if (Array.isArray(v)) return v.flatMap((x) => rowsIn(x, around));
  if (!isObject(v)) return [];
  const row = { ...around, ...flat(v) };
  const said = Object.fromEntries(Object.entries(row).filter(([c, x]) => typeof x !== 'object' && lengthOf(c) === undefined && !COUNT.test(c)));
  const inside = Object.values(row).flatMap((x) => (Array.isArray(x) ? rowsIn(x, said) : []));
  if (inside.length > 0) return inside;
  return Object.keys(row).some((c) => lengthOf(c) !== undefined) ? [row] : [];
}

/** Rows of a file: JSON, JSON lines (one that is cut off is left out), or a table with a header. */
function rowsOf(text: string): Row[] {
  const t = text.trim();
  if (/^[[{]/.test(t)) return rowsIn(json(t) ?? t.split('\n').map(json));
  const table = t.replace(/^sep=.*\n/, '');
  const head = table.split('\n', 1)[0] as string;
  const [separator] = ([',', ';', '\t'] as const).map((c) => [c, head.split(c).length] as const).sort((a, b) => b[1] - a[1])[0] as readonly [',' | ';' | '\t', number];
  return parseCsv(table, separator).map((r) => flat(r));
}

/** Before this there were no such records: a smaller number is how long something took. */
const SINCE = Date.parse('2015-01-01');

/** Milliseconds of a time written as a date, or as seconds, milliseconds or microseconds since 1970. */
function timeOf(v: unknown): number {
  const n = Number(v);
  const at = Number.isNaN(n) ? Date.parse(String(v)) : n > 1e14 ? n / 1000 : n > 1e11 ? n : n * 1000;
  return at > SINCE ? at : Number.NaN;
}

/** A number of 0 or more; "1,234" is one too. */
const amount = (v: unknown): number => Math.max(0, Number(typeof v === 'string' && /^\d{1,3}(,\d{3})+$/.test(v) ? v.replaceAll(',', '') : v) || 0);

const HOUR_MS = 3_600_000;
const DAY_MS = 24 * HOUR_MS;
/** Part of a day's requests that comes in its busiest hour (docs/web.md). */
const HOUR_OF_DAY = 0.17;
/** Nobody gets answers this long on average: a row must be the sum of many. */
const NO_ANSWER = 30_000;

const total = (values: readonly number[]) => values.reduce((a, b) => a + b, 0);
/** The same sums are often given again in their parts, one step deeper. */
const depth = (name: string) => name.split('.').length;

/** Requests of the busiest hour, wherever it begins, of `counts` requests at `times` (in order), each time standing for `width`. */
function busiestHour(times: readonly number[], counts: readonly number[], width: number): number | undefined {
  if (width > DAY_MS * 1.1) return undefined;
  const window = width > HOUR_MS ? DAY_MS : HOUR_MS;
  let [most, now, first] = [0, 0, 0];
  for (const [last, at] of times.entries()) {
    now += counts[last] as number;
    while (at - (times[first] as number) >= window) now -= counts[first++] as number;
    most = Math.max(most, now);
  }
  return window === DAY_MS ? Math.round(most * HOUR_OF_DAY) : most;
}

/** Reads a record, or says why it cannot be used. */
export function usageOf(text: string): Usage | NoUsage {
  const rows = rowsOf(text);
  const columns = [...new Set(rows.slice(0, 200).flatMap(Object.keys))];
  const column = (...names: readonly RegExp[]) => names.map((n) => columns.find((c) => n.test(c))).find((c) => c !== undefined);
  const lengths = (l: Length) => columns.filter((c) => lengthOf(c) === l).sort((a, b) => depth(a) - depth(b));
  const [[whole], [fresh], [answer], [cached], [all], stored] = [lengths('prompt'), lengths('fresh'), lengths('answer'), lengths('cached'), lengths('total'), lengths('stored').filter((c, _, some) => depth(c) === depth(some[0] as string))];
  const question = whole ?? fresh;
  if (question === undefined || answer === undefined) return 'unknown';
  const [time, end, count] = [column(...TIME), column(...END), column(COUNT)];

  const read = rows.map((r) => ({
    r,
    asked: amount(r[question]),
    before: cached === undefined ? 0 : amount(r[cached]),
    kept: total(stored.map((c) => amount(r[c]))),
    written: amount(r[answer]),
    n: count === undefined ? 1 : amount(r[count]),
  }));
  /**
   * Whether what was read before is counted apart from the question. The sum of a row says it, or a question shorter
   * than its part read before; else the names do: Anthropic's own count it apart.
   */
  const apart = (() => {
    if (whole === undefined) return true;
    const some = read.filter((x) => x.before > 0);
    if (all !== undefined && some.length > 0) {
      const off = (with_: number) => total(some.map((x) => Math.abs(amount(x.r[all]) - x.asked - x.written - with_ * (x.before + x.kept))));
      return off(1) < off(0);
    }
    return some.some((x) => x.before > x.asked) || /cache_read_input/.test(cached ?? '');
  })();
  const good = read
    .map((x) => ({ ...x, asked: x.asked + (apart ? x.before + x.kept : 0), at: time === undefined ? Number.NaN : timeOf(x.r[time]) }))
    .filter((x) => x.asked > 0 && x.written > 0 && x.n > 0);
  if (good.length === 0) return 'unknown';

  const requests = total(good.map((g) => g.n));
  const mean = (f: (g: (typeof good)[number]) => number) => total(good.map(f)) / requests;
  const [prompt, reply] = [mean((g) => g.asked), mean((g) => g.written)];
  const timed = good.filter((g) => Number.isFinite(g.at)).sort((a, b) => a.at - b.at);
  const single = good.every((g) => g.n === 1);
  // Sums begin on the hour, all of them; without the number of requests in them they say nothing of one.
  if (count === undefined && (reply > NO_ANSWER || (timed.length > 1 && timed.every((g) => g.at % HOUR_MS === 0)))) return 'summed';

  const spread = (f: (g: (typeof good)[number]) => number, m: number) => Number((Math.sqrt(mean((g) => (f(g) - m) ** 2)) / m).toFixed(2));
  const own: State['own'] = {
    prompt: Math.round(prompt),
    answer: Math.max(2, Math.round(reply)),
    ...(cached === undefined ? {} : { cached: Number(Math.min(0.99, mean((g) => g.before) / prompt).toFixed(3)) }),
  };
  if (single) {
    const longest = good.map((g) => g.asked + g.written).sort((a, b) => a - b)[Math.ceil(0.999 * good.length) - 1] as number;
    Object.assign(own, { promptSpread: spread((g) => g.asked, prompt), answerSpread: spread((g) => g.written, reply), longest: Math.max(1000, Math.ceil((longest * 1.1) / 1000) * 1000) });
  }

  // Of the columns that name people, the one that tells the most of them apart.
  const named = (some: readonly string[]) => Math.max(0, ...some.map((c) => new Set(good.map((g) => String(g.r[c] ?? '').trim()).filter(Boolean)).size));
  const people = named(columns.filter((c) => PERSON.test(c))) || named(columns.filter((c) => KEY.test(c)));
  const usage: Usage = { requests, own, ...(people > 0 ? { people } : {}) };
  if (timed.length < 2) return usage;

  const times = timed.map((g) => g.at);
  const [from, to] = [times[0] as number, times.at(-1) as number];
  // How long a sum is: as it says, else the shortest time between two of them.
  const lasts = end === undefined ? times.map((at, i) => at - (times[i - 1] ?? at)) : timed.map((g) => timeOf(g.r[end]) - g.at);
  const width = single ? 0 : lasts.reduce((least, w) => (w > 0 ? Math.min(least, w) : least), Number.POSITIVE_INFINITY);
  if (width === Number.POSITIVE_INFINITY) return usage;
  const busiest = busiestHour(times, timed.map((g) => g.n), width);
  return { ...usage, hours: (to + width - from) / HOUR_MS, ...(busiest === undefined ? {} : { busiest }) };
}

/** The numbers of a record as assumptions; how often each asks needs to know how many they are. */
export const ownFrom = (u: Usage, people = u.people): State['own'] => (u.busiest !== undefined && people ? { ...u.own, perHour: Number((u.busiest / people).toPrecision(3)) } : u.own);
