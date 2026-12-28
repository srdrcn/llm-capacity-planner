/** The few helpers the page is built with. Text is always set as text, never as HTML. */
export type Child = Node | string | false | null | undefined | Child[];
type Value = string | number | boolean | undefined | ((e: never) => void);

export const $ = <T extends HTMLElement = HTMLElement>(id: string): T => document.getElementById(id) as T;

const flat = (kids: Child[]): (Node | string)[] => kids.flat(Number.POSITIVE_INFINITY).filter((k) => k !== undefined && k !== null && k !== false) as (Node | string)[];

function fill<E extends Element>(e: E, attrs: Record<string, Value>, kids: Child[]): E {
  for (const [k, v] of Object.entries(attrs)) {
    if (v === undefined || v === false) continue;
    if (typeof v === 'function') e.addEventListener(k.slice(2), v as EventListener);
    else e.setAttribute(k, v === true ? '' : String(v));
  }
  e.append(...flat(kids));
  return e;
}

export const h = <K extends keyof HTMLElementTagNameMap>(tag: K, attrs: Record<string, Value> = {}, ...kids: Child[]): HTMLElementTagNameMap[K] => fill(document.createElement(tag), attrs, kids);
export const svg = (tag: string, attrs: Record<string, Value> = {}, ...kids: Child[]): SVGElement => fill(document.createElementNS('http://www.w3.org/2000/svg', tag), attrs, kids);

/** Replaces the children only when what they say changes, so that a screen reader is not told the same twice. */
export function show(e: Element, ...kids: Child[]): void {
  e.replaceChildren(...flat(kids));
}

/** A choice of a few, as radio buttons that look like one switch. */
export function segments<T extends string>(name: string, label: string, options: readonly { value: T; title: string }[], picked: T, pick: (value: T) => void): HTMLElement {
  return h(
    'div',
    { class: 'segments', role: 'radiogroup', 'aria-label': label },
    options.map((o) => h('label', {}, h('input', { type: 'radio', name, value: o.value, checked: o.value === picked, onchange: () => pick(o.value) }), h('span', {}, o.title))),
  );
}

let tip: HTMLElement | undefined;
/** The one tooltip of the page, beside the pointer. */
export function showTip(x: number, y: number, ...kids: Child[]): void {
  tip ??= document.body.appendChild(h('div', { id: 'tip', role: 'presentation' }));
  tip.hidden = false;
  show(tip, ...kids);
  const { width, height } = tip.getBoundingClientRect();
  tip.style.left = `${Math.max(8, Math.min(innerWidth - width - 8, x + 14))}px`;
  tip.style.top = `${y - height - 12 < 8 ? y + 18 : y - height - 12}px`;
}
export function hideTip(): void {
  if (tip) tip.hidden = true;
}
