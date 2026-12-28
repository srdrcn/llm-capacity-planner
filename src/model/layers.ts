import type { AttentionGroup } from './types';

/** One decoder layer's attention, as config.json describes it. */
export interface LayerShape {
  attn: boolean;
  recurrent: boolean;
  kvHeads: number;
  k: number;
  v: number;
  window?: number;
  every?: number;
  index?: { heads: number; size: number };
  fp8?: number;
  bytes?: number;
}

/** Layers that cache the same things, counted together. */
export function groupLayers(shapes: LayerShape[]): AttentionGroup[] {
  const groups = new Map<string, AttentionGroup>();
  for (const s of shapes) {
    if (!s.attn) continue;
    const { attn: _, recurrent: __, k, v, window, every, index, fp8, bytes, kvHeads } = s;
    const shape = { kvHeads, keyLength: k, valueLength: v, ...(window ? { window } : {}), ...(every ? { every } : {}), ...(index ? { index } : {}), ...(fp8 ? { fp8 } : {}), ...(bytes ? { bytes } : {}) };
    const key = JSON.stringify(shape);
    const g = groups.get(key);
    if (g) g.layers++;
    else groups.set(key, { layers: 1, ...shape });
  }
  return [...groups.values()];
}

/** Rounded to 3 decimals. */
export function round3(n: number): number {
  return Math.round(n * 1000) / 1000;
}
