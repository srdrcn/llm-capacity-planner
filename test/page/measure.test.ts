import { describe, expect, it } from 'vitest';
import { startCommand, testCommand } from '../../src/page/command';
import { paceFrom, readPrinted, testOf } from '../../src/page/measure';
import { wordMs } from '../../src/sizing/bench';
import { usual } from '../../src/sizing/load';
import { wayOf } from '../helpers/answers';

/** The summary `vllm bench serve` prints at its end. */
const printed = `============ Serving Benchmark Result ============
Successful requests:                     128
Failed requests:                         0
Maximum request concurrency:             32
Benchmark duration (s):                  41.03
Total input tokens:                      460,800
Total generated tokens:                  57600
Request throughput (req/s):              3.12
---------------Time to First Token----------------
Mean TTFT (ms):                          812.40
Median TTFT (ms):                        640.10
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          21.90
Median TPOT (ms):                        20.50
P99 TPOT (ms):                           30.01
==================================================`;

describe('the visitor’s own measurement', () => {
  it('a test like the load, over in a few minutes', () => {
    const chat = usual('chat', 200, true);
    // What was read before does not count, answers are cut short.
    expect(testOf(chat, 31.6)).toEqual({ prompt: 3600, answer: 500, clients: 32, requests: 128 });
    // Few at once are still asked for often enough.
    expect(testOf({ ...chat, prompt: 100, answer: 10 }, 1)).toEqual({ prompt: 200, answer: 100, clients: 4, requests: 20 });
    expect(testOf({ ...chat, prompt: 1e6 }, 1e4)).toEqual({ prompt: 8000, answer: 500, clients: 64, requests: 256 });
  });

  it('the commands that start a copy and test it, loading the model from where it was read', () => {
    const hf = { id: 'a/b', hub: 'huggingface' as const };
    const t = { prompt: 3600, answer: 500, clients: 32, requests: 128 };
    expect(startCommand(hf, { longest: 40_000 }, { tp: 1, cache: 'bf16' })).toBe('vllm serve a/b --max-model-len 40000');
    expect(startCommand(hf, { longest: 131_072 }, { tp: 4, cache: 'fp8' })).toBe('vllm serve a/b --tensor-parallel-size 4 --max-model-len 131072 --kv-cache-dtype fp8');
    expect(testCommand(hf, t)).toBe('vllm bench serve --model a/b --dataset-name random --random-input-len 3600 --random-output-len 500 --max-concurrency 32 --num-prompts 128 --ignore-eos');
    // What the engine's team adds on the card: their word for a cache of this format, not for another.
    const start = { env: ['VLLM_ENGINE_READY_TIMEOUT_S=3600'], args: ['--tool-call-parser x'], cache: { format: 'nvfp4' as const, keys: 1, args: ['--kv-cache-dtype nvfp4', '--attention-config.indexer_kv_dtype fp8'] } };
    expect(startCommand(hf, { longest: 40_000 }, { tp: 1, cache: 'nvfp4' }, start)).toBe('VLLM_ENGINE_READY_TIMEOUT_S=3600 vllm serve a/b --max-model-len 40000 --kv-cache-dtype nvfp4 --attention-config.indexer_kv_dtype fp8 --tool-call-parser x');
    expect(startCommand(hf, { longest: 40_000 }, { tp: 1, cache: 'fp8' }, start)).toContain('--max-model-len 40000 --kv-cache-dtype fp8 --tool-call-parser x');
    // On some cards they use other files of the same model.
    const other = { id: 'c/d', env: [], args: [] };
    expect([startCommand(hf, { longest: 40_000 }, { tp: 1, cache: 'bf16' }, other), testCommand(hf, t, other)]).toEqual(['vllm serve c/d --max-model-len 40000', testCommand({ ...hf, id: 'c/d' }, t)]);
    // vLLM looks at Hugging Face unless told otherwise.
    const ms = { ...hf, hub: 'modelscope' as const };
    expect(startCommand(ms, { longest: 40_000 }, { tp: 1, cache: 'bf16' })).toBe('VLLM_USE_MODELSCOPE=True vllm serve a/b --max-model-len 40000');
    expect(startCommand(ms, { longest: 40_000 }, { tp: 1, cache: 'bf16' }, start)).toMatch(/^VLLM_ENGINE_READY_TIMEOUT_S=3600 VLLM_USE_MODELSCOPE=True vllm serve a\/b --max-model-len 40000 --tool-call-parser x$/);
    expect(testCommand(ms, t)).toMatch(/^VLLM_USE_MODELSCOPE=True vllm bench serve --model a\/b /);
  });

  it('reads what the test prints', () => {
    expect(readPrinted(printed)).toEqual({ prompt: 3600, answer: 450, clients: 32, wordMs: 20.5 });
    for (const line of ['Successful requests', 'Maximum request concurrency', 'Total input tokens', 'Total generated tokens', 'Median TPOT']) expect(readPrinted(printed.split('\n').filter((l) => !l.startsWith(line)).join('\n')), line).toBeUndefined();
    expect(readPrinted(printed.replace('128', '0'))).toBeUndefined();
    expect(readPrinted('')).toBeUndefined();
  });

  it('how the steps of that server compare with the computed ones', () => {
    const way = wayOf('gpt-oss-120b', 'H200');
    const p = { prompt: 3600, answer: 450, clients: 32, wordMs: 1 };
    const ms = wordMs(way, p);
    expect(paceFrom({ ...p, wordMs: ms }, way)).toBeCloseTo(1, 10);
    expect(paceFrom({ ...p, wordMs: ms * 1.5 }, way)).toBeCloseTo(1.5, 10);
  });
});
