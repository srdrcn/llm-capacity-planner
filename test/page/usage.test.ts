import { describe, expect, it } from 'vitest';
import { ownFrom, usageOf, type Usage } from '../../src/page/usage';

/** A list of requests as an export writes them. */
const rows = (...r: Record<string, unknown>[]) => JSON.stringify(r);
const at = (minutes: number) => new Date(Date.parse('2026-12-01T09:00:00Z') + minutes * 60_000).toISOString();
const read = (text: string): Usage => {
  const u = usageOf(text);
  if (typeof u === 'string') throw new Error(u);
  return u;
};
const table = (head: string, ...lines: unknown[][]) => [head, ...lines.map((l) => l.map((v) => (typeof v === 'object' ? `"${JSON.stringify(v).replaceAll('"', '""')}"` : String(v))).join(','))].join('\n');

describe('a row for each request', () => {
  it('how long questions and answers are, and how many come in the busiest hour, wherever it begins', () => {
    const u = read(
      table(
        'Time,User ID,Prompt Tokens,Completion Tokens,Cached Tokens',
        [at(0), 'a', 1000, 100, 0],
        [at(50), 'a', 3000, 300, 1500],
        [at(70), 'b', 2000, 200, 1500],
        [at(100), 'a', 2000, 200, 0],
        [at(109), 'c', 2000, 200, 0],
        [at(400), 'c', 2000, 200, 0],
      ),
    );
    expect(u).toEqual({ requests: 6, people: 3, hours: 400 / 60, busiest: 4, own: { prompt: 2000, answer: 200, promptSpread: 0.29, answerSpread: 0.29, longest: 4000, cached: 0.25 } });
    // How often each asks: by the people named, or by as many as the visitor says they are.
    expect(ownFrom(u)).toEqual({ ...u.own, perHour: 1.33 });
    expect(ownFrom(u, 40).perHour).toBe(0.1);
    expect(ownFrom({ requests: 1, own: {}, people: 5 })).toEqual({});
    expect(ownFrom({ requests: 1, own: {}, busiest: 5 })).toEqual({});
  });

  it('LiteLLM: the question holds its part read before; people are told apart by the column that names most of them', () => {
    const head = 'request_id,call_type,api_key,key_alias,user,end_user,model,spend,prompt_tokens,completion_tokens,total_tokens,cache_read_tokens,cache_write_tokens,start_time,end_time,completion_start_time,cache_hit,cache_key';
    const line = (i: number, prompt: number, cached: number) => [`r${i}`, 'acompletion', 'hash1', 'team', 'owner', `customer-${i % 3}`, 'gpt', 0.01, prompt, 200, prompt + 200, cached, 0, `2026-12-01 09:0${i}:10.000`, `2026-12-01 09:0${i}:20.000`, `2026-12-01 09:0${i}:11.000`, 'False', `k${i}`];
    expect(read(table(head, line(1, 1000, 500), line(2, 3000, 2500), line(3, 2000, 0), line(4, 2000, 0)))).toMatchObject({ requests: 4, people: 3, busiest: 4, own: { prompt: 2000, answer: 200, cached: 0.375 } });
  });

  it('Langfuse: lengths inside a column, each part counted apart, said by their sum', () => {
    const line = (i: number, d: Record<string, number>) => [`o${i}`, 'GENERATION', `2026-12-01 09:0${i}:10.123456`, `u${i}`, d, { input: 0.1, total: 0.2 }, 0.2];
    const details = { input: 100, output: 50, input_cached_tokens: 900, total: 1050 };
    expect(read(table('id,type,start_time,user_id,usage_details,cost_details,total_cost', line(1, details), line(2, details)))).toMatchObject({ people: 2, busiest: 2, own: { prompt: 1000, answer: 50, cached: 0.9 } });
    // The page's own download names them another way.
    expect(read(rows({ id: 'x', startTime: at(0), userId: 'u', inputUsage: 100, outputUsage: 50, totalUsage: 150, calculatedInputCost: 7 }))).toMatchObject({ people: 1, own: { prompt: 100, answer: 50 } });
    // Broken details are none.
    expect(usageOf(table('id,usage_details', ['a', '{cut']))).toBe('unknown');
  });

  it('Anthropic: what was read before and what is kept for later are counted apart, and given twice', () => {
    const usage = { input_tokens: 1000, cache_creation_input_tokens: 1000, cache_read_input_tokens: 8000, cache_creation: { ephemeral_5m_input_tokens: 1000, ephemeral_1h_input_tokens: 0 }, output_tokens: 100 };
    const [a, b] = [{ created_at: at(0), usage, metadata: { user_id: 'a' }, tags: ['x'] }, { created_at: at(1), usage, metadata: { user_id: 'b' }, tags: null }];
    const want = { requests: 2, people: 2, hours: 1 / 60, busiest: 2, own: { prompt: 10_000, answer: 100, promptSpread: 0, answerSpread: 0, longest: 12_000, cached: 0.8 } };
    // A list, a line for each, or a list inside an object.
    expect(usageOf(rows(a, b))).toEqual(want);
    expect(usageOf(`${JSON.stringify(a)}\n\n${JSON.stringify(b)}\n{"cut": `)).toEqual(want);
    expect(usageOf(JSON.stringify({ page: 1, requests: 2, usage: { input_tokens: 2000, output_tokens: 200 }, small: [1], data: [a, b] }, null, 2))).toEqual(want);
    // Even where little was read before, by the names.
    expect(read(rows({ input_tokens: 1000, cache_read_input_tokens: 10, output_tokens: 5 })).own.prompt).toBe(1010);
  });

  it('OpenAI: the question holds its part read before; parts of parts do not count', () => {
    const usage = { prompt_tokens: 1000, completion_tokens: 300, prompt_tokens_details: { cached_tokens: 400, audio_tokens: 0 }, completion_tokens_details: { reasoning_tokens: 250 } };
    expect(read(rows({ created: 1_796_100_000, usage, choices: [{ message: { role: 'assistant' } }] }, { created: 1_796_100_060, usage }))).toMatchObject({ busiest: 2, own: { prompt: 1000, answer: 300, cached: 0.4 } });
  });

  it('OpenRouter: names the other way round', () => {
    expect(read(table('generation_id,created_at,api_key_name,tokens_prompt,tokens_completion,tokens_reasoning,native_tokens_cached', ['g', at(0), 'k', 1000, 100, 50, 200]))).toMatchObject({ people: 1, own: { prompt: 1000, answer: 100, cached: 0.2 } });
  });

  it('separators, quotes, thousands and the first line of a table made with Excel', () => {
    const want = { requests: 2, own: { prompt: 1500, answer: 150 } };
    expect(usageOf('sep=;\ninput_tokens;output_tokens\n1000;100\n2000;200')).toMatchObject(want);
    expect(usageOf('input_tokens\toutput_tokens\tnote\n1000\t100\t"a, b; c"\n2000\t200\t')).toMatchObject(want);
    expect(usageOf('input_tokens,output_tokens\r\n"1,000",100\r\n"2,000",200\r\n')).toMatchObject(want);
  });

  it('times as seconds, milliseconds or microseconds since 1970, or as dates; not how long something took', () => {
    const hours = (time: (minutes: number) => unknown) => read(rows(...[1, 31].map((m) => ({ timestamp: time(m), prompt_tokens: 10, completion_tokens: 5 })))).hours;
    const s = Date.parse('2026-12-01') / 1000;
    expect(hours((m) => s + m * 60)).toBeCloseTo(0.5, 9);
    expect(hours((m) => String((s + m * 60) * 1e3))).toBeCloseTo(0.5, 9);
    expect(hours((m) => (s + m * 60) * 1e6)).toBeCloseTo(0.5, 9);
    expect(hours(at)).toBeCloseTo(0.5, 9);
    for (const none of [() => true, () => null, () => '', () => 'dün', (m: number) => m / 10]) expect(hours(none)).toBeUndefined();
  });

  it('without names or times, only what can be known', () => {
    const own = { prompt: 10, answer: 5, promptSpread: 0, answerSpread: 0, longest: 1000 };
    expect(usageOf(rows({ prompt_tokens: 10, completion_tokens: 5 }))).toEqual({ requests: 1, own });
    expect(usageOf(rows(...[1, 91].map((m) => ({ time: at(m), prompt_tokens: 10, completion_tokens: 5 }))))).toEqual({ requests: 2, hours: 1.5, busiest: 1, own });
    // A key stands for a person only when nobody is named.
    expect(read(rows({ user: '', api_key: 'x', prompt_tokens: 10, completion_tokens: 5 }, { user: null, api_key: 'y', prompt_tokens: 10, completion_tokens: 5 })).people).toBe(2);
    expect(read(rows({ user: 'a', api_key: 'x', prompt_tokens: 10, completion_tokens: 5 }, { user: 'a', api_key: 'y', prompt_tokens: 10, completion_tokens: 5 })).people).toBe(1);
  });

  it('requests that failed, with nothing asked or answered, do not count', () => {
    expect(usageOf(rows({ prompt_tokens: 0, completion_tokens: 0 }, { prompt_tokens: 100, completion_tokens: '' }, { prompt_tokens: 100, completion_tokens: 1 }, { prompt_tokens: 'n/a', completion_tokens: 7 }))).toMatchObject({ requests: 1, own: { prompt: 100, answer: 2 } });
    expect(usageOf(rows({ prompt_tokens: 0, completion_tokens: 0 }))).toBe('unknown');
  });

  it('a long record: the longest requests but one in a thousand', () => {
    const u = read(JSON.stringify(Array.from({ length: 200_000 }, (_, i) => ({ time: at(i / 200 + 0.5), user: `u${i % 10}`, prompt_tokens: i < 200 ? 1e6 : 1000 + (i % 7) * 100, completion_tokens: 200 }))));
    expect(u.own.longest).toBe(2000);
    expect(u).toMatchObject({ requests: 200_000, people: 10, busiest: 12_000 });
  });
});

describe('a row for the sum of many requests', () => {
  /** OpenAI's own usage: hours or days, each with what was asked in it. */
  const bucket = (start: string, seconds: number, ...results: Record<string, unknown>[]) => ({ object: 'bucket', start_time: Date.parse(start) / 1000, end_time: Date.parse(start) / 1000 + seconds, results });
  const sum = (n: number, over = {}) => ({ object: 'organization.usage.completions.result', input_tokens: 2000 * n, input_cached_tokens: 500 * n, input_audio_tokens: 0, output_tokens: 300 * n, num_model_requests: n, user_id: null, api_key_id: null, ...over });

  it('gives the means of one request, and the busiest hour of those by the hour', () => {
    const page = { object: 'page', data: [bucket('2026-12-01T09:00:00Z', 3600, sum(100, { user_id: 'a' }), sum(20, { user_id: 'b' })), bucket('2026-12-01T10:00:00Z', 3600, sum(60, { user_id: 'a' })), bucket('2026-12-01T11:00:00Z', 3600)] };
    expect(usageOf(JSON.stringify(page))).toEqual({ requests: 180, people: 2, hours: 2, busiest: 120, own: { prompt: 2000, answer: 300, cached: 0.25 } });
    // Shorter sums are put together to an hour.
    const minutes = Array.from({ length: 90 }, (_, i) => bucket(at(i), 60, sum(i < 60 ? 1 : 3)));
    expect(read(JSON.stringify(minutes)).busiest).toBe(30 + 90);
  });

  it('by the day: the busiest hour has a sixth of the busiest day', () => {
    // LiteLLM's activity of a day.
    const day = (date: string, n: number) => ({ date, metrics: { spend: 1, prompt_tokens: 1000 * n, completion_tokens: 100 * n, total_tokens: 1100 * n, api_requests: n }, breakdown: { models: { gpt: { metrics: { prompt_tokens: 7, completion_tokens: 7, api_requests: 7 } } } } });
    expect(usageOf(JSON.stringify({ results: [day('2026-12-01', 1000), day('2026-12-02', 3000), day('2026-12-04', 2000)], metadata: { page: 1 } }))).toEqual({ requests: 6000, hours: 96, busiest: 510, own: { prompt: 1000, answer: 100 } });
    // OpenRouter's table: several models a day.
    const u = read(table('date,model,requests,prompt_tokens,completion_tokens,reasoning_tokens,cached_tokens', ['2026-12-01', 'a', 100, 1e5, 1e4, 0, 0], ['2026-12-01', 'b', 100, 1e5, 1e4, 0, 0], ['2026-12-02', 'a', 50, 5e4, 5e3, 0, 0]));
    expect(u).toMatchObject({ requests: 250, busiest: 34, own: { prompt: 1000, answer: 100, cached: 0 } });
    expect(u.own).not.toHaveProperty('longest');
  });

  it('by the month, or of one day only, the busiest hour is not known', () => {
    const line = (date: string) => [date, 100, 1e5, 1e4];
    const head = 'date,requests,prompt_tokens,completion_tokens';
    expect(usageOf(table(head, line('2026-10-01'), line('2026-11-01')))).toEqual({ requests: 200, own: { prompt: 1000, answer: 100 }, hours: 62 * 24 });
    expect(usageOf(table(head, line('2026-12-01')))).toEqual({ requests: 100, own: { prompt: 1000, answer: 100 } });
    expect(usageOf(table(head, line('2026-12-01'), line('2026-12-01')))).toEqual({ requests: 200, own: { prompt: 1000, answer: 100 } });
  });

  it('is not taken for a request when it does not say how many there were', () => {
    // Anthropic's console, by the day.
    const console_ = table('usage_date_utc,model_version,api_key,usage_input_tokens_no_cache,usage_input_tokens_cache_write_5m,usage_input_tokens_cache_write_1h,usage_input_tokens_cache_read,usage_output_tokens', ['2026-12-01', 'm', 'k', 1000, 1, 2, 3, 100], ['2026-12-02', 'm', 'k', 1000, 1, 2, 3, 100]);
    expect(usageOf(console_)).toBe('summed');
    // Without times, by an answer nobody could have got.
    expect(usageOf(rows({ inputTokens: 5e6, outputTokens: 1e6 }))).toBe('summed');
    // The same columns for each request are fine: the part not read before, with the rest.
    expect(read(console_.replace('2026-12-01', at(1)).replace('2026-12-02', at(3))).own).toMatchObject({ prompt: 1006, cached: 0.003 });
  });
});

describe('no record', () => {
  it('a file that says nothing of lengths, or is none', () => {
    for (const text of ['', 'hello', 'a,b\n1,2', 'prompt_tokens\n5', '[]', '[1, 2', '{"a": 1', '{"a": 1}', '{\n"a": 1\n}', '[{"completion_tokens": 5}]', '[{"max_tokens": 5, "tokens_per_second": 7, "total_tokens": 9}]']) expect(usageOf(text), text).toBe('unknown');
  });
});
