/** How the speed of each person falls as people come: the computed line, the band down to the bad case, the least speed asked for. */
import type { CurvePoint } from '../../sizing/advice';
import type { Purpose } from '../../sizing/load';
import { fast, num, UNIT } from '../text';
import { h, hideTip, showTip, svg } from './dom';

export interface Growing {
  points: CurvePoint[];
  /** People now, and the least tokens a second. */
  people: number;
  least: number;
  purpose: Purpose;
}

const HEIGHT = 260;
const EDGE = { left: 44, right: 14, top: 16, bottom: 40 };

/** Round steps for an axis: 1, 2 or 5 times a power of ten. */
function stepOf(most: number, about: number): number {
  const raw = most / about;
  const ten = 10 ** Math.floor(Math.log10(raw));
  return ([1, 2, 5, 10].find((k) => k * ten >= raw) as number) * ten;
}

export function chartOf({ points, people, least, purpose }: Growing, width: number): HTMLElement {
  const { name, each } = UNIT[purpose];
  const most = (points.at(-1) as CurvePoint).people;
  // A nearly empty server is so fast that the part that matters would be a thin strip: cut there.
  const top = Math.min(Math.max(...points.map((p) => p.tokS)), least * 5) * each;
  const x = (v: number) => EDGE.left + (v / most) * (width - EDGE.left - EDGE.right);
  const y = (tokS: number) => HEIGHT - EDGE.bottom - (Math.min(top, tokS * each) / top) * (HEIGHT - EDGE.top - EDGE.bottom);
  const line = (of: (p: CurvePoint) => number) => {
    const alive = points.filter((p) => of(p) > 0);
    return alive.map((p) => `${x(p.people).toFixed(1)},${y(of(p)).toFixed(1)}`);
  };
  const [usual, bad] = [line((p) => p.tokS), line((p) => p.badTokS)];
  const ends = (list: string[]) => (list.length ? [...list, `${(list.at(-1) as string).split(',')[0]},${y(0).toFixed(1)}`] : []);
  const band = [...ends(usual), ...ends(bad).reverse()];
  const [sx, sy] = [stepOf(most, width < 480 ? 4 : 7), stepOf(top, 4)];
  const ticks = (to: number, by: number) => Array.from({ length: Math.floor(to / by + 1e-9) + 1 }, (_, i) => i * by);
  const guide = svg('line', { class: 'guide', y1: EDGE.top, y2: HEIGHT - EDGE.bottom, visibility: 'hidden' });
  const dot = svg('circle', { class: 'dot', r: 5, visibility: 'hidden' });
  const nearest = (px: number) => points.reduce((a, b) => (Math.abs(x(b.people) - px) < Math.abs(x(a.people) - px) ? b : a));
  const here = points.find((p) => p.people === people) as CurvePoint;
  const at = (p: CurvePoint, clientX: number, clientY: number) => {
    guide.setAttribute('x1', String(x(p.people)));
    guide.setAttribute('x2', String(x(p.people)));
    guide.setAttribute('visibility', 'visible');
    dot.setAttribute('cx', String(x(p.people)));
    dot.setAttribute('cy', String(y(p.tokS)));
    dot.setAttribute('visibility', p.tokS > 0 ? 'visible' : 'hidden');
    showTip(clientX, clientY, h('b', {}, p.tokS > 0 ? `${fast(p.tokS, purpose)}/sn` : 'Sıra hiç erimez'), h('span', {}, `${num(p.people)} kişi`), h('span', {}, p.badTokS > 0 ? `Kötü ihtimalde ${fast(p.badTokS, purpose)}/sn` : 'Kötü ihtimalde sıra hiç erimez'), h('span', {}, `İstenen en az ${fast(least, purpose)}/sn`));
  };
  const leave = () => {
    guide.setAttribute('visibility', 'hidden');
    dot.setAttribute('visibility', 'hidden');
    hideTip();
  };
  let chosen = points.indexOf(here);
  const picture = svg(
    'svg',
    {
      viewBox: `0 0 ${width} ${HEIGHT}`,
      width,
      height: HEIGHT,
      class: 'chart',
      role: 'img',
      tabindex: 0,
      'aria-label': `Kişi sayısı arttıkça kişi başı hız: ${num(here.people)} kişide saniyede ${fast(here.tokS, purpose)}. Kaç kişiye kaç kart gerektiği aşağıdaki tabloda.`,
      onpointermove: (e: PointerEvent) => at(nearest(((e.clientX - picture.getBoundingClientRect().left) * width) / picture.getBoundingClientRect().width), e.clientX, e.clientY),
      onpointerleave: leave,
      onblur: leave,
      onkeydown: (e: KeyboardEvent) => {
        const by = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
        if (!by) return;
        e.preventDefault();
        chosen = Math.max(0, Math.min(points.length - 1, chosen + by));
        const p = points[chosen] as CurvePoint;
        const box = picture.getBoundingClientRect();
        at(p, box.left + (x(p.people) * box.width) / width, box.top + 40);
      },
    },
    ticks(top, sy).map((v) => [svg('line', { class: 'grid', x1: EDGE.left, x2: width - EDGE.right, y1: y(v / each), y2: y(v / each) }), svg('text', { class: 'tick', x: EDGE.left - 8, y: y(v / each) + 4, 'text-anchor': 'end' }, num(v, 1))]),
    ticks(most, sx).map((v) => svg('text', { class: 'tick', x: x(v), y: HEIGHT - EDGE.bottom + 18, 'text-anchor': v === 0 ? 'start' : 'middle' }, num(v))),
    svg('text', { class: 'tick', x: width - EDGE.right, y: HEIGHT - 4, 'text-anchor': 'end' }, 'kişi'),
    svg('polygon', { class: 'band', points: band.join(' ') }),
    svg('line', { class: 'least', x1: EDGE.left, x2: width - EDGE.right, y1: y(least), y2: y(least) }),
    svg('text', { class: 'name', x: (x(people) < width * 0.4 ? x(people) : EDGE.left) + 8, y: y(least) - 7 }, `İstenen en az ${fast(least, purpose)}/sn`),
    svg('polyline', { class: 'line', points: usual.join(' ') }),
    svg('line', { class: 'now', x1: x(people), x2: x(people), y1: EDGE.top, y2: HEIGHT - EDGE.bottom }),
    here.tokS > 0 && svg('circle', { class: 'dot', r: 5, cx: x(here.people), cy: y(here.tokS) }),
    svg('text', { class: 'name strong', x: x(people) + (x(people) > width * 0.7 ? -8 : 8), y: EDGE.top + 6, 'text-anchor': x(people) > width * 0.7 ? 'end' : 'start' }, `Şimdi: ${num(people)} kişi`),
    guide,
    dot,
  );
  return h(
    'figure',
    { class: 'growth' },
    h('figcaption', {}, `Yoğun anda kişi başı hız (${name}/sn)`),
    picture as unknown as HTMLElement,
    h('ul', { class: 'legend' }, h('li', {}, h('i', { class: 'key line' }), 'Hesaplanan'), h('li', {}, h('i', { class: 'key band' }), 'Kötü ihtimale kadar olan pay')),
  );
}
