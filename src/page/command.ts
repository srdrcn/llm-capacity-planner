/** The commands the page gives, for a Linux shell: one starts a copy of the model, the other measures it. */
import type { Load } from '../sizing/load';
import type { ModelInfo } from '../web/model';

type Named = Pick<ModelInfo, 'id' | 'hub'>;

/** The engine takes a model from Hugging Face unless told otherwise; one read from ModelScope may have another name there. */
const vllm = (m: Named, ...words: string[]): string => [...(m.hub === 'modelscope' ? ['VLLM_USE_MODELSCOPE=True'] : []), 'vllm', ...words].join(' ');

/** Starts one copy. */
export const startCommand = (m: Named, l: Pick<Load, 'longest'>, way: { tp: number; small: boolean }): string =>
  vllm(m, 'serve', m.id, ...(way.tp > 1 ? [`--tensor-parallel-size ${way.tp}`] : []), `--max-model-len ${Math.round(l.longest)}`, ...(way.small ? ['--kv-cache-dtype fp8'] : []));

/** A load for the engine's own test: tokens of a request and of its answer, requests at once and in all. */
export interface Test {
  prompt: number;
  answer: number;
  clients: number;
  requests: number;
}

/** Puts that load on the copy just started. */
export const testCommand = (m: Named, t: Test): string =>
  vllm(m, 'bench serve', `--model ${m.id}`, '--dataset-name random', `--random-input-len ${t.prompt}`, `--random-output-len ${t.answer}`, `--max-concurrency ${t.clients}`, `--num-prompts ${t.requests}`, '--ignore-eos');
