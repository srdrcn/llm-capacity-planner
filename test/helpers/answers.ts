/** Answers of the service for real models (test/fixtures/answers), for the tests of what the page works out from them. */
import { readFileSync } from 'node:fs';
import type { CacheFormat } from '../../src/model/vllm-kv';
import type { Way } from '../../src/sizing/size';
import type { CardAnswer, ModelAnswer } from '../../src/web/model';

export type Sample = 'gpt-oss-120b' | 'qwen3.5-9b' | 'glm-5';
const kept = new Map<Sample, ModelAnswer>();

export function answerOf(name: Sample): ModelAnswer {
  const a = kept.get(name) ?? (JSON.parse(readFileSync(`test/fixtures/answers/${name}.json`, 'utf8')) as ModelAnswer);
  kept.set(name, a);
  return a;
}

export const cardOf = (name: Sample, card: string): CardAnswer => answerOf(name).cards.find((c) => c.name === card)!;

/** A copy of a model on `tp` cards, its conversations stored this way. */
export function wayOf(name: Sample, card: string, tp = 1, cache: CacheFormat = 'bf16'): Way {
  const way = cardOf(name, card).ways.find((w) => w.tp === tp && w.cache === cache);
  if (!way) throw new Error(`${name} has no such way on the ${card}`);
  return way;
}
