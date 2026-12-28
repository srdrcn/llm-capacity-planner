/** What the parts of the page share: the choices, the answer for the model, what is worked out from both. */
import { rater } from '../../sizing/advice';
import type { SiteMiss } from '../../web/check';
import type { Suggestions } from '../../web/discover';
import type { ModelAnswer, Problem } from '../../web/model';
import type { FoundModel } from '../../web/sources';
import { paceOf, type State } from '../state';
import type { Rate, View } from '../view';

export interface Status {
  models: string[];
  cards?: { count: number; readAt: string };
  kernels: { version: string; published: string };
  accuracy: SiteMiss[];
  engine: { checked: string; checkedOn: string; latest?: string };
}

export interface App {
  state: State;
  answer?: ModelAnswer;
  view?: View;
  suggestions?: Suggestions;
  status?: Status;
  /** Takes a change of the choices and shows its answer. */
  change(patch: Partial<State>): void;
  /** What one copy takes on each way of a card of an answer; worked out once. */
  rate(a: ModelAnswer): Rate;
  model(id: string): Promise<ModelAnswer>;
}

export type Trouble = Problem | 'offline' | 'server';
export class Failure extends Error {
  constructor(readonly problem: Trouble) {
    super(problem);
  }
}

export async function api<T>(path: string): Promise<T> {
  let res: Response;
  try {
    res = await fetch(path);
  } catch {
    throw new Failure('offline');
  }
  const body = (await res.json().catch(() => ({}))) as T & { problem?: Problem };
  if (!res.ok) throw new Failure(body.problem ?? 'server');
  return body;
}

export const suggestions = (): Promise<Suggestions> => api('/api/models');
export const status = (): Promise<Status> => api('/api/status');
export const find = async (words: string): Promise<FoundModel[]> => (await api<{ models: FoundModel[] }>(`/api/models?q=${encodeURIComponent(words)}`)).models;

/** Answers already read, and the step times worked out from them, kept while the page is open. */
export function memory(state: () => State): Pick<App, 'model' | 'rate'> {
  const answers = new Map<string, Promise<ModelAnswer>>();
  const rates = new WeakMap<ModelAnswer, { pace?: number; rate: Rate }>();
  return {
    model(id) {
      const known = answers.get(id);
      if (known) return known;
      const read = api<ModelAnswer>(`/api/model?id=${encodeURIComponent(id)}`);
      answers.set(id, read);
      read.catch(() => answers.delete(id));
      return read;
    },
    rate(a) {
      const { pace } = state();
      const known = rates.get(a);
      if (known && known.pace === pace) return known.rate;
      const rate = rater(paceOf({ ...(pace === undefined ? {} : { pace }) }));
      rates.set(a, { ...(pace === undefined ? {} : { pace }), rate });
      return rate;
    },
  };
}
