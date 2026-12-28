/** The commands the page gives, for a Linux shell: one starts a copy of the model, the other measures it. */
import type { Load } from '../sizing/load';
import type { Way } from '../sizing/size';
import type { CardAnswer, ModelInfo } from '../web/model';

type Named = Pick<ModelInfo, 'id' | 'hub'>;
type Start = CardAnswer['start'];

/** The engine takes a model from Hugging Face unless told otherwise; one read from ModelScope may have another name there. */
const vllm = (m: Named, ...words: string[]): string => [...(m.hub === 'modelscope' ? ['VLLM_USE_MODELSCOPE=True'] : []), 'vllm', ...words].join(' ');

/** Starts one copy; `start`: what the engine's team adds on this card. */
export function startCommand(m: Named, l: Pick<Load, 'longest'>, way: Pick<Way, 'tp' | 'cache'>, start?: Start): string {
  const usual = way.cache === 'bf16' ? [] : [`--kv-cache-dtype ${way.cache}`];
  const cache = start?.cache?.format === way.cache ? start.cache.args : usual;
  return [...(start?.env ?? []), vllm(m, 'serve', start?.id ?? m.id, ...(way.tp > 1 ? [`--tensor-parallel-size ${way.tp}`] : []), `--max-model-len ${Math.round(l.longest)}`, ...cache, ...(start?.args ?? []))].join(' ');
}

/** A load for the engine's own test: tokens of a request and of its answer, requests at once and in all. */
export interface Test {
  prompt: number;
  answer: number;
  clients: number;
  requests: number;
}

/** Puts that load on the copy just started. */
export const testCommand = (m: Named, t: Test, start?: Start): string =>
  vllm(m, 'bench serve', `--model ${start?.id ?? m.id}`, '--dataset-name random', `--random-input-len ${t.prompt}`, `--random-output-len ${t.answer}`, `--max-concurrency ${t.clients}`, `--num-prompts ${t.requests}`, '--ignore-eos');
