/**
 * The time of one step of the engine, as a plain sum of measured parts. In a step every running request gets one word
 * and prompts are read in the room that is left. src/kernels/cost.ts condenses a model on a card and a split into these
 * few numbers; everything that depends on people, cards or speed is then computed from them, in the page too.
 * All times are microseconds.
 */
export interface StepCost {
  /** Of every step: what the layers cost whatever the load, and the waits of the all-reduces. */
  fixed: number;
  /** For each token that passes through the layers. */
  token: number;
  /** Mixture of experts: reading every expert of every layer, and the logarithm of the chance that a token leaves one out. */
  experts?: { all: number; miss: number };
  /** Attention of the requests that are writing: a step's part and each request's. */
  write: [number, number];
  /** Attention of the prompts being read: a step's part and each token's. */
  read: [number, number];
  /**
   * What attention adds with the length of the conversation: for each earlier token a request (writing) or a token
   * (reading) looks back at, `window` of them at most (null: all).
   */
  look: { window: number | null; write: number; read: number }[];
  /** Choosing words: a step's part and each word's. */
  word: [number, number];
}

/** What a step has to do. */
export interface StepLoad {
  /** Requests writing, and the mean length of their conversations in tokens. */
  writing: number;
  context: number;
  /** Prompt tokens read, and the tokens before each of them, summed. */
  reading?: number;
  before?: number;
  /** Prompts read to their end: their first word is chosen in this step. */
  started?: number;
}

/**
 * The server's own processor picks, checks and sends out the words while the cards work on the next step: a step cannot
 * be shorter than this for each request in it. Seen in small models on fast cards, where one engine never passed about
 * 40,000 words a second.
 */
const SERVER_US = 25;

/** Experts read by a step of `tokens` tokens. */
const experts = (c: StepCost, tokens: number) => (c.experts ? c.experts.all * (1 - Math.exp(c.experts.miss * tokens)) : 0);

export function stepUs(c: StepCost, { writing, context, reading = 0, before = 0, started = 0 }: StepLoad): number {
  const tokens = writing + reading;
  let t = c.fixed + c.token * tokens + experts(c, tokens) + c.word[0] + c.word[1] * (writing + started);
  if (writing > 0) t += c.write[0] + c.write[1] * writing;
  if (reading > 0) t += c.read[0] + c.read[1] * reading;
  for (const l of c.look) {
    const back = l.window ?? Number.POSITIVE_INFINITY;
    if (writing > 0) t += l.write * writing * Math.min(context, back);
    if (reading > 0) t += l.read * Math.min(before, reading * back);
  }
  return Math.max(t, SERVER_US * (writing + started));
}
