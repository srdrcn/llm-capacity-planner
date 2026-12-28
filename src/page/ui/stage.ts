/**
 * The moving picture: people on the left send requests, the ones that find no room wait in the lane, the cards write the
 * answers, a finished answer flies back. Where each request is comes from the simulation (../traffic.ts); here each one
 * is only drawn on its way there.
 */
import { momentOf, type Run, type Traffic } from '../traffic';

/** What one copy looks like, and the shares of a card's memory that never change. */
export interface Look {
  /** Cards a copy is split over. */
  tp: number;
  model: number;
  work: number;
}

export interface Counters {
  writing: number;
  waiting: number;
  /** Share of the conversation memory in use, over the copies shown. */
  used: number;
}

export interface Stage {
  play(t: Traffic, look: Look): void;
  /** Stops or goes on; returns whether it is moving. */
  toggle(): boolean;
  moving(): boolean;
}

interface Sprite {
  run: number;
  request: number;
  x: number;
  y: number;
  slot: number;
  state: 'waiting' | 'running' | 'back';
}

interface Box {
  x: number;
  y: number;
  w: number;
  h: number;
}

interface Plan {
  wide: boolean;
  height: number;
  people: { x: number; y: number }[];
  lane: Box;
  copies: Box[];
  cells: Box[][];
  titles: { text: string; x: number; y: number }[];
}

const MOST_CELLS = 96;
/** Width of the memory's drawing. */
const TANK = 24;
const FONT = 'system-ui, -apple-system, "Segoe UI", Roboto, sans-serif';
const [STRONG, SMALL] = [`600 13px ${FONT}`, `12px ${FONT}`];
const SHEET = { ratio: 1.45, least: 24, most: 58 };
const COLORS = ['line', 'muted', 'text', 'surface', 's1', 's2', 's3', 'rest', 'idle'] as const;
type Colors = Record<(typeof COLORS)[number], string>;

/** The most requests of a run that are on the cards together. */
function peakOf(run: Run, from: number): number {
  const events = run.requests.flatMap((_, i) => ((run.served.done[i] as number) < from ? [] : [[run.served.begun[i] as number, 1] as const, [run.served.done[i] as number, -1] as const]));
  events.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  let now = 0;
  let most = 1;
  for (const [, by] of events) most = Math.max(most, (now += by));
  return most;
}

/** Places for `count` answers, as large as fits: sheets of paper while there are few, small squares when there are many. */
function grid(box: Box, count: number): Box[] {
  let best = { w: 0, h: 0, columns: 1, gap: 4 };
  for (let columns = 1; columns <= count; columns++) {
    const rows = Math.ceil(count / columns);
    const gap = count > 24 ? 4 : 8;
    const [w, h] = [(box.w - gap * (columns - 1)) / columns, (box.h - gap * (rows - 1)) / rows];
    // A sheet is wider than it is high; a small place is a square.
    const height = Math.min(h, w / SHEET.ratio, SHEET.most);
    const place = height >= SHEET.least ? { w: height * SHEET.ratio, h: height } : { w: Math.min(w, h, SHEET.least), h: Math.min(w, h, SHEET.least) };
    if (place.w * place.h > best.w * best.h) best = { ...place, columns, gap };
  }
  const { w, h, columns, gap } = best;
  const rows = Math.ceil(count / columns);
  const y0 = box.y + (box.h - rows * h - (rows - 1) * gap) / 2;
  return Array.from({ length: count }, (_, i) => ({ x: box.x + (i % columns) * (w + gap), y: y0 + Math.floor(i / columns) * (h + gap), w, h }));
}

/** Where everything is, for a canvas `w` wide. */
function planOf(w: number, t: Traffic, cells: number): Plan {
  const wide = w >= 600;
  const n = t.runs.length;
  const height = wide ? (n > 4 ? 380 : 320) : n > 2 ? 560 : 480;
  const top = 26;
  const people: Plan['people'] = [];
  const figures = (box: Box) => {
    const step = { x: 25, y: 34 };
    const columns = Math.max(1, Math.min(t.figures, Math.floor(box.w / step.x)));
    const rows = Math.ceil(t.figures / columns);
    const dy = Math.min(step.y, box.h / rows);
    const [x0, y0] = [box.x + (box.w - columns * step.x) / 2 + step.x / 2, box.y + (box.h - rows * dy) / 2 + dy / 2];
    for (let i = 0; i < t.figures; i++) people.push({ x: x0 + (i % columns) * step.x, y: y0 + Math.floor(i / columns) * dy });
  };
  let lane: Box;
  let area: Box;
  if (wide) {
    const pw = Math.min(200, w * 0.25);
    figures({ x: 0, y: top, w: pw, h: height - top });
    lane = { x: pw + 26, y: top, w: 74, h: height - top - 2 };
    area = { x: lane.x + lane.w + 26, y: top, w: w - lane.x - lane.w - 27, h: height - top - 2 };
  } else {
    figures({ x: 0, y: top, w, h: 108 });
    lane = { x: 1, y: top + 140, w: w - 2, h: 40 };
    area = { x: 1, y: lane.y + lane.h + 34, w: w - 2, h: height - lane.y - lane.h - 36 };
  }
  const columns = wide ? (n <= 2 ? 1 : n <= 4 ? 2 : Math.ceil(n / 2)) : n <= 2 ? 1 : 2;
  const rows = Math.ceil(n / columns);
  const gap = 10;
  const [bw, bh] = [(area.w - gap * (columns - 1)) / columns, (area.h - gap * (rows - 1)) / rows];
  const copies = Array.from({ length: n }, (_, i) => ({ x: area.x + (i % columns) * (bw + gap), y: area.y + Math.floor(i / columns) * (bh + gap), w: bw, h: bh }));
  return {
    wide,
    height,
    people,
    lane,
    copies,
    cells: copies.map((b) => grid({ x: b.x + TANK + 26, y: b.y + 32, w: b.w - TANK - 40, h: b.h - 44 }, cells)),
    titles: [
      { text: 'Kişiler', x: 1, y: 12 },
      { text: 'Sıra', x: lane.x, y: lane.y - 14 },
      { text: t.copies > n ? `Kartlar (${n} / ${t.copies.toLocaleString('tr-TR')} kopya)` : 'Kartlar', x: area.x, y: area.y - 14 },
    ],
  };
}

export function stageOf(canvas: HTMLCanvasElement, onMoment: (c: Counters) => void): Stage {
  const ctx = canvas.getContext('2d') as CanvasRenderingContext2D;
  const still = matchMedia('(prefers-reduced-motion: reduce)');
  let traffic: Traffic | undefined;
  let look: Look = { tp: 1, model: 0, work: 0 };
  let plan: Plan | undefined;
  let colors = {} as Colors;
  let group = 1;
  let from: number[] = [];
  let sprites = new Map<string, Sprite>();
  let slots: boolean[][] = [];
  let atUs = 0;
  let last = 0;
  let told = 0;
  let paused = still.matches;
  let visible = true;
  let frame = 0;
  /** Figures that just got their answer, and until when they show it. */
  let glad = new Map<number, number>();

  const readColors = () => {
    const css = getComputedStyle(canvas);
    colors = Object.fromEntries(COLORS.map((c) => [c, css.getPropertyValue(`--${c}`).trim()])) as Colors;
  };

  const layout = () => {
    if (!traffic) return;
    const w = canvas.clientWidth;
    if (w === 0) return;
    const peak = Math.max(...traffic.runs.map((r) => peakOf(r, (traffic as Traffic).startUs)));
    group = Math.ceil(peak / MOST_CELLS);
    plan = planOf(w, traffic, Math.max(4, Math.ceil(peak / group)));
    const ratio = devicePixelRatio || 1;
    canvas.style.height = `${plan.height}px`;
    canvas.width = Math.round(w * ratio);
    canvas.height = Math.round(plan.height * ratio);
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    readColors();
    for (const s of sprites.values()) {
      const to = target(s, 0);
      [s.x, s.y] = [to.x, to.y];
    }
  };

  /** Where a request belongs now; `place`: its place in the lane. */
  const target = (s: Sprite, place: number): { x: number; y: number } => {
    const p = plan as Plan;
    if (s.state === 'running') {
      const list = p.cells[s.run] as Plan['cells'][number];
      const c = list[Math.min(list.length - 1, Math.floor(s.slot / group))] as (typeof list)[number];
      return { x: c.x + c.w / 2, y: c.y + c.h / 2 };
    }
    if (s.state === 'back') return p.people[(traffic as Traffic).runs[s.run]?.person[s.request] as number] as { x: number; y: number };
    const { lane } = p;
    if (p.wide) return { x: lane.x + 13 + (place % 4) * 16, y: lane.y + 16 + Math.floor(place / 4) * 16 };
    const columns = Math.floor((lane.w - 14) / 16);
    return { x: lane.x + 14 + (place % columns) * 16, y: lane.y + 12 + Math.floor(place / columns) * 16 };
  };
  const laneHolds = () => {
    const { lane, wide } = plan as Plan;
    return wide ? 4 * Math.floor((lane.h - 40) / 16) : 2 * Math.floor((lane.w - 14) / 16);
  };

  /** Moves the simulation to `atUs` and every request to its state there. */
  const advance = (jump: boolean): Counters => {
    const t = traffic as Traffic;
    const p = plan as Plan;
    let [writing, waiting, used] = [0, 0, 0];
    const present = new Set<string>();
    const place = (key: string, run: number, request: number, state: Sprite['state'], at: number) => {
      present.add(key);
      let s = sprites.get(key);
      if (!s) {
        const start = p.people[(t.runs[run] as Run).person[request] as number] as { x: number; y: number };
        s = { run, request, x: start.x, y: start.y, slot: -1, state };
        sprites.set(key, s);
      }
      s.state = state;
      if (state === 'running' && s.slot < 0) {
        const taken = slots[run] as boolean[];
        const free = taken.indexOf(false);
        s.slot = free < 0 ? taken.length : free;
        taken[s.slot] = true;
      }
      if (jump) {
        const to = target(s, at);
        [s.x, s.y] = [to.x, to.y];
      }
      return s;
    };
    t.runs.forEach((run, r) => {
      const m = momentOf(run, atUs, from[r]);
      from[r] = m.from;
      m.waiting.forEach((request) => place(`${r} ${request}`, r, request, 'waiting', waiting++));
      for (const x of m.running) place(`${r} ${x.request}`, r, x.request, 'running', 0);
      writing += m.running.length;
      used += m.used / t.runs.length;
    });
    for (const [key, s] of sprites) {
      if (present.has(key)) continue;
      if (s.slot >= 0) (slots[s.run] as boolean[])[s.slot] = false;
      s.slot = -1;
      s.state = 'back';
      if (jump) sprites.delete(key);
    }
    return { writing, waiting, used };
  };

  const rounded = (b: Box, r: number) => {
    ctx.beginPath();
    ctx.roundRect(b.x, b.y, b.w, b.h, r);
  };

  const figure = (x: number, y: number, color: string, size: number) => {
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(x, y - 6 * size, 4.4 * size, 0, 7);
    ctx.fill();
    ctx.beginPath();
    ctx.moveTo(x - 7.5 * size, y + 8 * size);
    ctx.quadraticCurveTo(x - 7.5 * size, y, x, y);
    ctx.quadraticCurveTo(x + 7.5 * size, y, x + 7.5 * size, y + 8 * size);
    ctx.closePath();
    ctx.fill();
  };

  /** An answer being written: a sheet whose lines fill; still empty while the question is read. */
  const sheet = (b: Box, share: number, corner: number) => {
    const color = share > 0 ? colors.s3 : colors.s2;
    rounded(b, corner);
    ctx.fillStyle = colors.surface;
    ctx.fill();
    ctx.fillStyle = color;
    ctx.globalAlpha = 0.16;
    ctx.fill();
    ctx.globalAlpha = 1;
    const lines = b.h > 40 ? 4 : 3;
    const [edge, width] = [b.w * 0.13, b.w * 0.74];
    const by = (b.h - 2 * edge) / (lines - 1);
    let left = share * (lines - 0.4);
    for (let i = 0; i < lines; i++) {
      const long = i === lines - 1 ? 0.6 : 1;
      const line = { x: b.x + edge, y: b.y + edge + i * by - 1.5, w: width * long, h: 3 };
      rounded(line, 1.5);
      ctx.fillStyle = colors.rest;
      ctx.fill();
      const part = Math.max(0, Math.min(long, left));
      left -= long;
      if (part <= 0.03) continue;
      rounded({ ...line, w: width * part }, 1.5);
      ctx.fillStyle = colors.s3;
      ctx.fill();
    }
  };
  /** The same when there is no room for lines: a square that fills. */
  const square = (b: Box, share: number, corner: number) => {
    ctx.save();
    rounded(b, corner);
    ctx.fillStyle = share > 0 ? colors.s3 : colors.s2;
    ctx.globalAlpha = 0.3;
    ctx.fill();
    ctx.globalAlpha = 1;
    ctx.clip();
    ctx.fillRect(b.x, b.y + b.h * (1 - share), b.w, b.h * share);
    ctx.restore();
  };
  /** The way the requests go. */
  const arrow = (x: number, y: number, down: boolean) => {
    ctx.strokeStyle = colors.idle;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    if (down) {
      ctx.moveTo(x - 5, y - 3);
      ctx.lineTo(x, y + 2);
      ctx.lineTo(x + 5, y - 3);
    } else {
      ctx.moveTo(x - 3, y - 5);
      ctx.lineTo(x + 2, y);
      ctx.lineTo(x - 3, y + 5);
    }
    ctx.stroke();
  };

  const draw = (dt: number, c: Counters) => {
    const [t, p] = [traffic as Traffic, plan as Plan];
    const ease = 1 - Math.exp(-dt * 7);
    ctx.clearRect(0, 0, canvas.clientWidth, p.height);
    ctx.font = STRONG;
    ctx.textBaseline = 'middle';
    ctx.fillStyle = colors.muted;
    for (const x of p.titles) ctx.fillText(x.text, x.x, x.y);

    // The lane.
    ctx.strokeStyle = colors.line;
    ctx.lineWidth = 1;
    rounded(p.lane, 10);
    ctx.stroke();
    const holds = laneHolds();
    if (p.wide) for (const x of [p.lane.x - 13, p.lane.x + p.lane.w + 13]) arrow(x, p.lane.y + p.lane.h / 2, false);
    else arrow(p.lane.x + p.lane.w / 2, p.lane.y - 14, true);
    if (c.waiting === 0) {
      ctx.fillStyle = colors.muted;
      ctx.font = SMALL;
      ctx.textAlign = 'center';
      ctx.fillText('boş', p.lane.x + p.lane.w / 2, p.lane.y + p.lane.h / 2);
      ctx.textAlign = 'left';
      ctx.font = STRONG;
    }
    if (c.waiting > holds) {
      ctx.fillStyle = colors.text;
      const text = `+${(c.waiting - holds).toLocaleString('tr-TR')}`;
      if (p.wide) ctx.fillText(text, p.lane.x + 10, p.lane.y + p.lane.h - 14);
      else ctx.fillText(text, p.lane.x + p.lane.w - ctx.measureText(text).width - 2, p.lane.y - 14);
    }

    // Each copy: its cards, its memory, the answers being written.
    const talk = 1 - look.model - look.work;
    const shares = new Map<number, number[]>();
    t.runs.forEach((run, r) => {
      const b = p.copies[r] as Box;
      const m = momentOf(run, atUs, from[r]);
      ctx.strokeStyle = colors.line;
      rounded(b, 10);
      ctx.stroke();
      ctx.fillStyle = colors.muted;
      ctx.font = SMALL;
      const roomy = b.w > 250;
      if (roomy) ctx.fillText('Bellek', b.x + 12, b.y + 16);
      ctx.textAlign = 'right';
      const name = `${r + 1}. kopya${roomy && look.tp > 1 ? `, ${look.tp} kart` : ''}`;
      ctx.fillText(name, b.x + b.w - 12, b.y + 16);
      ctx.textAlign = 'left';
      // The memory of a card, filled from the bottom.
      const tank = { x: b.x + 12, y: b.y + (roomy ? 30 : 12), w: TANK, h: b.h - (roomy ? 42 : 24) };
      ctx.save();
      rounded(tank, 5);
      ctx.fillStyle = colors.rest;
      ctx.globalAlpha = 0.45;
      ctx.fill();
      ctx.globalAlpha = 1;
      ctx.clip();
      let y = tank.y + tank.h;
      for (const [share, color] of [[look.model, colors.s1], [look.work, colors.idle], [talk * m.used, colors.s3]] as const) {
        const height = share * tank.h;
        ctx.fillStyle = color;
        ctx.fillRect(tank.x, y - height, tank.w, Math.max(0, height - 2));
        y -= height;
      }
      ctx.restore();
      // Empty places, then the answers in them.
      const list = p.cells[r] as Box[];
      const corner = Math.min(5, (list[0] as Box).h / 4);
      ctx.fillStyle = colors.rest;
      ctx.globalAlpha = 0.4;
      for (const cell of list) {
        rounded(cell, corner);
        ctx.fill();
      }
      ctx.globalAlpha = 1;
      const filled = new Map<number, { sum: number; count: number }>();
      for (const x of m.running) {
        const s = sprites.get(`${r} ${x.request}`);
        const person = run.person[x.request] as number;
        shares.set(person, [...(shares.get(person) ?? []), x.share]);
        if (!s) continue;
        const to = target(s, 0);
        // Still on its way: drawn as a dot below.
        if (Math.hypot(to.x - s.x, to.y - s.y) > 6) continue;
        const cell = Math.min(list.length - 1, Math.floor(s.slot / group));
        const f = filled.get(cell) ?? { sum: 0, count: 0 };
        filled.set(cell, { sum: f.sum + x.share, count: f.count + 1 });
      }
      for (const [i, f] of filled) (list[i] as Box).h >= SHEET.least ? sheet(list[i] as Box, f.sum / f.count, corner) : square(list[i] as Box, f.sum / f.count, corner);
    });

    // The people: grey while they read or work, orange while they wait, green while words come.
    const waits = new Set<number>();
    for (const s of sprites.values()) if (s.state === 'waiting') waits.add((t.runs[s.run] as Run).person[s.request] as number);
    p.people.forEach(({ x, y }, i) => {
      const own = shares.get(i);
      const until = glad.get(i) ?? 0;
      const lift = until > 0 ? 1 + 0.22 * Math.sin(Math.min(1, until / 0.45) * Math.PI) : 1;
      if (until > 0) glad.set(i, until - dt);
      figure(x, y - 3, own || until > 0 ? colors.s3 : waits.has(i) ? colors.s2 : colors.idle, lift);
      if (!own) return;
      // How much of the answer is there.
      const share = Math.max(...own);
      ctx.fillStyle = colors.rest;
      rounded({ x: x - 8, y: y + 8, w: 16, h: 3 }, 1.5);
      ctx.fill();
      ctx.fillStyle = colors.s3;
      rounded({ x: x - 8, y: y + 8, w: Math.max(1.5, 16 * share), h: 3 }, 1.5);
      ctx.fill();
    });

    // Requests on their way, and those that wait.
    let place = 0;
    for (const [key, s] of sprites) {
      const at = s.state === 'waiting' ? place++ : 0;
      if (at >= holds) continue;
      const to = target(s, at);
      s.x += (to.x - s.x) * ease;
      s.y += (to.y - s.y) * ease;
      const near = Math.hypot(to.x - s.x, to.y - s.y);
      if (s.state === 'back' && near < 5) {
        glad.set((t.runs[s.run] as Run).person[s.request] as number, 0.45);
        sprites.delete(key);
        continue;
      }
      if (s.state === 'running' && near <= 6) continue;
      ctx.beginPath();
      ctx.arc(s.x, s.y, 5, 0, 7);
      ctx.fillStyle = s.state === 'back' ? colors.s3 : colors.s2;
      ctx.fill();
    }
  };

  /** Everything of the play before is gone. */
  const begin = (t: Traffic) => {
    atUs = t.startUs;
    from = t.runs.map(() => 0);
    sprites = new Map();
    slots = t.runs.map(() => []);
    glad = new Map();
  };

  const step = (now: number) => {
    frame = 0;
    if (!traffic || !plan) return;
    // A tab that slept does not run after the time it missed.
    const dt = Math.min(0.1, (now - last) / 1000);
    last = now;
    atUs += dt * 1e6 * traffic.speed;
    const over = atUs >= traffic.endUs;
    if (over) begin(traffic);
    const c = advance(over);
    draw(dt, c);
    if (now - told > 250) {
      told = now;
      onMoment(c);
    }
    go();
  };
  const go = () => {
    if (frame || paused || !visible || !traffic) return;
    frame = requestAnimationFrame(step);
  };
  const stop = () => {
    cancelAnimationFrame(frame);
    frame = 0;
  };
  const picture = () => {
    if (!traffic || !plan) return;
    const c = advance(true);
    draw(0, c);
    onMoment(c);
  };

  new ResizeObserver(() => {
    if (!traffic || Math.round(canvas.clientWidth * (devicePixelRatio || 1)) === canvas.width) return;
    layout();
    picture();
  }).observe(canvas);
  new IntersectionObserver((entries) => {
    visible = entries.at(-1)?.isIntersecting ?? true;
    if (visible) {
      last = performance.now();
      go();
    } else stop();
  }).observe(canvas);
  matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => {
    readColors();
    if (paused) picture();
  });

  return {
    play(t, l) {
      traffic = t;
      look = l;
      begin(t);
      layout();
      // A picture for those who want nothing to move: a while after the start, when the cards are at work.
      if (still.matches) atUs = t.startUs + (t.endUs - t.startUs) * 0.4;
      picture();
      last = performance.now();
      go();
    },
    toggle() {
      paused = !paused;
      last = performance.now();
      if (paused) stop();
      else go();
      return !paused;
    },
    moving: () => !paused,
  };
}
