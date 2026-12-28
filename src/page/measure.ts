/**
 * The visitor's own measurement: the load to test with (vLLM's own load test makes it), reading what it prints, and how
 * the steps of that server compare with the computed ones. Nothing leaves the browser.
 */
import { wordMs } from '../sizing/bench';
import type { Load } from '../sizing/load';
import type { Engine } from '../sizing/simulate';
import type { Test } from './command';

/** Fewer than this at once, or in all, would measure little but chance. */
const LEAST = { clients: 4, requests: 20 };

/** A load the test can make and that is over in a few minutes; `atOnce`: the most requests written at the same time. */
export function testOf(l: Load, atOnce: number): Test {
  const clients = Math.max(LEAST.clients, Math.min(64, Math.round(atOnce)));
  return { prompt: Math.round(Math.min(8000, Math.max(200, l.prompt * (1 - l.cached)))), answer: Math.round(Math.min(500, Math.max(100, l.answer))), clients, requests: Math.max(LEAST.requests, 4 * clients) };
}

/** What the test printed. */
export interface Printed {
  prompt: number;
  answer: number;
  clients: number;
  /** Milliseconds between two words, the middle request's. */
  wordMs: number;
}

/** Reads the test's summary; undefined when a line it needs is missing. */
export function readPrinted(text: string): Printed | undefined {
  const value = (label: string) => {
    const m = new RegExp(`${label}\\s*:?\\s*([\\d.,]+)`, 'i').exec(text);
    return m ? Number((m[1] as string).replaceAll(',', '')) : Number.NaN;
  };
  const requests = value('Successful requests');
  const printed = { prompt: value('Total input tokens') / requests, answer: value('Total generated tokens') / requests, clients: value('Maximum request concurrency'), wordMs: value('Median TPOT \\(ms\\)') };
  return Object.values(printed).every((v) => v > 0 && Number.isFinite(v)) ? printed : undefined;
}

/** The measured time of a step over the computed one, on the same way of running the model. */
export const paceFrom = (p: Printed, engine: Engine): number => p.wordMs / wordMs(engine, p);
