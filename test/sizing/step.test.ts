import { describe, expect, it } from 'vitest';
import { stepUs, type StepCost } from '../../src/sizing/step';

const cost = (over: Partial<StepCost> = {}): StepCost => ({ fixed: 1000, token: 0, write: [0, 0], read: [0, 0], look: [], word: [0, 0], ...over });

describe('stepUs', () => {
  it('adds up what a step has to do', () => {
    const c = cost({ token: 2, write: [100, 3], read: [200, 0.5], look: [{ window: null, write: 0.01, read: 0.001 }], word: [40, 1] });
    // 1000 fixed, 10 tokens, writing, looking back at 500 tokens each, 10 words.
    expect(stepUs(c, { writing: 10, context: 500 })).toBeCloseTo(1000 + 20 + 100 + 30 + 50 + 40 + 10, 9);
    // 200 tokens read as well, with 1,000 before each, of a prompt that ends here.
    expect(stepUs(c, { writing: 10, context: 500, reading: 200, before: 200_000, started: 1 })).toBeCloseTo(1250 + 400 + 200 + 100 + 200 + 1, 9);
    expect(stepUs(c, { writing: 0, context: 0, reading: 200, before: 0 })).toBeCloseTo(1000 + 400 + 200 + 100 + 40, 9);
  });

  it('a window ends the looking back, of what is written and of what is read', () => {
    const c = cost({ look: [{ window: 128, write: 1, read: 0.1 }] });
    expect(stepUs(c, { writing: 2, context: 100 })).toBe(1200);
    expect(stepUs(c, { writing: 2, context: 9000 })).toBe(1256);
    expect(stepUs(c, { writing: 0, context: 0, reading: 10, before: 500 })).toBe(1050);
    expect(stepUs(c, { writing: 0, context: 0, reading: 10, before: 50_000 })).toBe(1128);
  });

  it('reads the experts its tokens use, and never more than all of them', () => {
    // A token uses 8 of 128: it leaves one out with a chance of 15 / 16.
    const c = cost({ fixed: 0, experts: { all: 1600, miss: Math.log(15 / 16) } });
    expect(stepUs(c, { writing: 1, context: 0 })).toBeCloseTo(100, 6);
    expect(stepUs(c, { writing: 2, context: 0 })).toBeCloseTo(1600 * (1 - (15 / 16) ** 2), 6);
    expect(stepUs(c, { writing: 1, context: 0, reading: 5000 })).toBeCloseTo(1600, 6);
  });

  it('is never shorter than the server needs to send the words out', () => {
    expect(stepUs(cost(), { writing: 100, context: 0 })).toBe(2500);
    expect(stepUs(cost(), { writing: 100, context: 0, reading: 10, started: 20 })).toBe(3000);
  });
});
