/** The page: the choices on the left, the answer on the right. Everything after the model is read is worked out here. */
import type { Load, Purpose } from '../../sizing/load';
import type { Service } from '../../sizing/advice';
import type { Order, Proposed, Rule, Suggestions } from '../../web/discover';
import type { CardAnswer } from '../../web/model';
import { addressOf, cardKey, MOST_CARDS, MOST_PEOPLE, priceWithin, START, stateOf, within, type Mode, type OwnKey, type State } from '../state';
import { headlineOf, LEFT_OUT, listedLine, nameOf, notesOf, num, ORDER, parameters, percent, PROBLEM, PURPOSE, rough, sceneOf, tilesOf, UNIT, usd, VERDICT, WORDS, words } from '../text';
import { trafficOf } from '../traffic';
import { viewOf, type Shown, type View } from '../view';
import { Failure, find, memory, status, suggestions, type App, type Trouble } from './app';
import { $, h, segments, show } from './dom';
import { screenOf } from './screen';
import { stageOf } from './stage';
import { TABS, typed, type Ready } from './tabs';

let state = stateOf(location.hash);
const app: App = { ...memory(() => state), state, change };
let trouble: Trouble | undefined;
let reading = '';

// --- the choices ------------------------------------------------------------------------------------------------------
/** A field that keeps what is typed in it: set from outside only while nobody is in it. */
const put = (input: HTMLInputElement, value: string) => {
  if (document.activeElement !== input) input.value = value;
};

function stepper(label: string): { box: HTMLElement; more: HTMLElement; set(n: number): void } {
  let now = 1;
  const to = (n: number | undefined) => {
    if (n === undefined || !app.view?.shown) return;
    const cards = Math.round(Math.min(MOST_CARDS, Math.max(1, n)));
    if (cards !== now || state.cards === undefined) change({ card: app.view.shown.card.id, cards });
  };
  const input: HTMLInputElement = h('input', { type: 'number', inputmode: 'numeric', min: 1, max: MOST_CARDS, 'aria-label': label, oninput: () => to(within(input.value, 1, MOST_CARDS)), onblur: () => (input.value = String(now)) });
  const less = h('button', { type: 'button', 'aria-label': 'Bir kart azalt', onclick: () => to(now - 1) }, '−');
  const more = h('button', { type: 'button', 'aria-label': 'Bir kart artır', onclick: () => to(now + 1) }, '+');
  return {
    box: h('span', { class: 'stepper' }, less, input, more),
    more,
    set(n) {
      now = n;
      less.disabled = n <= 1;
      put(input, String(n));
    },
  };
}

const [count, ownCount] = [stepper('Kart sayısı'), stepper('Kaç kartınız var')];

/** Models shown before "Daha fazla" is pressed. */
const FEW = 5;
let order: Order = 'downloaded';
let few = true;
function modelRows(): void {
  const s = app.suggestions;
  const row = (id: string, text: string, paramsB?: number) =>
    h('label', { class: 'row' }, h('input', { type: 'radio', name: 'model', value: id, checked: id === state.model, onchange: () => change({ model: id }) }), h('span', {}, h('span', { class: 'name' }, nameOf(id)), h('span', { class: 'size' }, paramsB ? parameters(paramsB) : ''), h('small', {}, text)));
  const all = s?.[order] ?? [];
  const first = few ? all.slice(0, FEW) : all;
  const read = app.answer?.model.asked === state.model ? app.answer?.model : undefined;
  const other = state.model && !first.some((m) => m.id === state.model) ? [row(state.model, `Seçtiğiniz model · ${read ? read.source : trouble ? PROBLEM[trouble].title : 'okunuyor…'}`, read?.paramsB)] : [];
  const rows = [...other, ...first.map((m) => row(m.id, listedLine(m, order), !m.unsure ? m.paramsB : m.id === state.model ? read?.paramsB : undefined))];
  const key = JSON.stringify([state.model, order, first.map((m) => m.id), app.answer?.model.asked, trouble]);
  $('modelOrder').hidden = all.length === 0;
  $('modelMore').hidden = all.length <= first.length;
  if ($('models').dataset.key === key) return;
  $('models').dataset.key = key;
  const inside = $('models').contains(document.activeElement);
  show($('models'), rows);
  if (inside) $('models').querySelector<HTMLInputElement>('input:checked')?.focus();
}

/** How the list is made and what is not in it, by name. */
function rules(s: Suggestions): void {
  const out = (Object.keys(LEFT_OUT) as Rule[]).filter((r) => s.leftOut[r].count > 0);
  const title = (r: Rule) => (r === 'untried' && !s.tried ? 'Ayda 100 binden az indiriliyor' : LEFT_OUT[r]);
  $('modelRules').hidden = false;
  show($('modelRules'), [
    h('summary', {}, 'Bu liste nasıl seçiliyor?'),
    h('p', {}, `${s.sources.join(' ve ')} sitelerinin öne çıkan ve en çok indirilen modelleri birleştirilir; ${s.tried ? 'vLLM ekibinin (modeli çalıştıran programı yapanlar) denediği modeller, bir de onların listesindeki yapımcıların ayda 100 binden çok indirilen modelleri gösterilir' : 'ayda 100 binden çok indirilen modeller gösterilir'}. Her sıralamada en çok 12 model yer alır. Liste 6 saatte bir kendiliğinden yenilenir; indirme sayısı bu sitelerin toplamıdır.`),
    h('p', {}, 'Listeye girmeyenler, en çok indirilenleriyle:'),
    h('ul', {}, out.map((r) => h('li', {}, h('b', {}, `${title(r)} (${num(s.leftOut[r].count)}): `), `${s.leftOut[r].most.map(nameOf).join(', ')}${s.leftOut[r].count > s.leftOut[r].most.length ? '…' : '.'}`))),
    h('p', {}, 'Bunların hepsini yukarıdaki arama kutusuna adını yazarak yine seçebilirsiniz.'),
  ]);
}

/** The slider runs by powers of ten: 10 people and 10,000 are both easy to set. */
const SLIDE = 1000;
const TOP = Math.log10(20_000);
const slid = (at: number): number => {
  const people = 10 ** ((at / SLIDE) * TOP);
  const by = people < 20 ? 1 : 10 ** Math.floor(Math.log10(people)) / (people < 100 ? 2 : 10);
  return Math.round(people / by) * by;
};

function modeMore(): void {
  const box = $('modeMore');
  if (state.mode === 'advise') {
    box.dataset.for = 'advise';
    const best = app.view?.best;
    show(box, best && h('p', { class: 'small muted' }, `Bu iş için önerimiz ${num(best.cards)} adet ${best.card.name}. Sayıyı ya da kartı sonuçta değiştirebilirsiniz.`));
    return;
  }
  if (state.mode === 'budget') {
    if (box.dataset.for !== 'budget') {
      const input = h('input', { type: 'number', inputmode: 'numeric', min: 1, id: 'usd', oninput: () => {
        const v = within(input.value, 1, 1e9);
        if (v !== undefined) change({ usd: v, card: undefined, cards: undefined });
      } });
      input.value = String(state.usd);
      show(box, h('label', { class: 'small', for: 'usd', id: 'usdLabel' }), input);
    }
    box.dataset.for = 'budget';
    $('usdLabel').textContent = state.pay === 'buy' ? 'Kartlar ve sunucu için ayırdığınız para ($)' : 'Kartların kirası için aylık bütçe ($)';
    return;
  }
  const cards = app.answer?.cards ?? [];
  const key = `own ${cards.length}`;
  if (box.dataset.for !== key) {
    box.dataset.for = key;
    const group = (label: string, segment: string) => h('optgroup', { label }, cards.filter((c) => c.segment === segment).map((c) => h('option', { value: c.id }, `${c.name} (${num(c.memoryGB)} GB)`)));
    const select = h('select', { id: 'card', 'aria-label': 'Kartınız', onchange: () => change({ card: select.value }) }, group('Sunucu kartları', 'datacenter'), group('İş istasyonu kartları', 'workstation'), group('Oyuncu kartları', 'consumer'));
    show(box, select, h('div', { style: 'display:flex;align-items:center;gap:12px' }, ownCount.box, h('span', { class: 'small muted' }, 'adet')));
  }
  if (app.view?.shown) $<HTMLSelectElement>('card').value = app.view.shown.card.id;
}

interface Field {
  key: OwnKey;
  label(p: Purpose): string;
  /** What is computed with over what the field shows. */
  times?(p: Purpose): number;
  digits?: number;
  hint(l: Load): string;
}
const FIELDS: Field[] = [
  { key: 'perHour', label: () => 'Kişi başı istek (en yoğun saatte)', digits: 1, hint: (l) => `Hepsi birlikte: en yoğun anda dakikada ${rough((l.people * l.perHour * 1.15) / 60)}` },
  { key: 'prompt', label: () => 'Bir istek kaç token? (önceki konuşma dahil)', hint: (l) => `Yaklaşık ${words(l.prompt)} kelime` },
  { key: 'cached', label: () => 'Bunun sunucuda hazır olan payı (%)', times: () => 0.01, hint: () => 'Konuşmanın daha önce okunmuş kısmı' },
  { key: 'answer', label: () => 'Bir cevap kaç token? (düşünme dahil)', hint: (l) => (l.thinking > 0 ? `Yaklaşık ${words(l.answer - l.thinking)} kelime cevap, ${words(l.thinking)} kelime düşünme` : `Yaklaşık ${words(l.answer)} kelime`) },
  { key: 'longest', label: () => 'İzin verilen en uzun istek (token)', hint: (l) => `Yaklaşık ${rough((l.longest * WORDS) / 300)} sayfa` },
  { key: 'tokS', label: (p) => `Yoğun anda en düşük hız (${UNIT[p].name}/sn)`, times: (p) => 1 / UNIT[p].each, digits: 1, hint: () => 'İnsan saniyede 3–4 kelime okur; düşünen modellerde hızlı olması bekleyişi kısaltır' },
];

const fields = FIELDS.map((f) => {
  const input = h('input', { type: 'number', inputmode: 'decimal', step: 'any', min: 0, oninput: () => {
    const own = { ...state.own };
    delete own[f.key];
    change({ own: { ...own, ...typed(f.key, input.value, f.times?.(state.purpose)) } });
  } });
  return { ...f, input, name: h('span'), small: h('small') };
});
/** Prices: of the card shown, and of a server without its cards. An empty field goes back to the published ones. */
function price(id: string, set: (value: string) => void): { box: HTMLElement; input: HTMLInputElement; name: HTMLElement; small: HTMLElement } {
  const input = h('input', { type: 'number', inputmode: 'decimal', step: 'any', min: 0, id, oninput: () => set(input.value) });
  const [name, small] = [h('span'), h('small')];
  return { box: h('label', {}, name, input, small), input, name, small };
}
/** The card the price field is about: the one shown, but the same one as long as somebody types, whatever is proposed meanwhile. */
let priceFor = '';
const cardPrice = price('cardPrice', (value) => {
  const { [priceFor]: _, ...others } = state.prices[state.pay];
  const v = priceWithin(state.pay, value);
  change({ prices: { ...state.prices, [state.pay]: v === undefined ? others : { ...others, [priceFor]: v } } });
});
cardPrice.input.onblur = () => schedule();
const serverPrice = price('serverPrice', (value) => change({ serverUsd: priceWithin('server', value) }));
const ownPrices = h('p', { class: 'small muted' });
function prices(view: View & { shown: Shown }): void {
  const buy = state.pay === 'buy';
  const own = state.prices[state.pay];
  if (document.activeElement !== cardPrice.input) priceFor = cardKey(view.shown.card.id);
  const card = view.cards.find((c) => cardKey(c.id) === priceFor) as CardAnswer;
  cardPrice.name.textContent = buy ? `Kart fiyatı: ${card.name}, tanesi ($)` : `Kira: ${card.name}, kart başına saatte ($)`;
  cardPrice.small.textContent =
    own[priceFor] !== undefined
      ? 'Sizin fiyatınız. Silerseniz yayımlanan fiyata döner.'
      : buy
        ? 'Liste fiyatı; mağazalar daha fazlasını isteyebilir. Teklif aldıysanız yazın.'
        : card.rent
          ? `${num(card.rent.clouds)} firmanın ortası; en ucuzu ${usd(card.rent.low)}. Teklif aldıysanız yazın.`
          : 'Baktığımız firmalarda kiralayan yok. Teklif aldıysanız yazın.';
  put(cardPrice.input, buy ? String(card.priceUsd) : card.rent ? String(card.rent.usual) : '');
  // The proposal may have moved to another card because of a price: it is still listed.
  const listed = view.cards.filter((c) => own[cardKey(c.id)] !== undefined);
  ownPrices.hidden = listed.length === 0;
  ownPrices.textContent = `Sizin yazdıklarınız: ${listed.map((c) => `${c.name} ${usd(own[cardKey(c.id)] as number)}`).join(', ')}.`;
  serverPrice.box.hidden = !buy;
  serverPrice.name.textContent = 'Bir sunucu, kartları hariç ($)';
  serverPrice.small.textContent = state.serverUsd === undefined ? 'Kabaca: kart belleğinin iki katı RAM’i olan bir makine. Sunucunuz varsa 0 yazın.' : 'Sizin fiyatınız. Silerseniz tahmine döner.';
  const { serversUsd, servers } = view.shown.purchase;
  put(serverPrice.input, String(Math.round(serversUsd / servers)));
}
const thinks = h('input', { type: 'checkbox', id: 'thinks', onchange: () => change({ thinks: thinks.checked }) });
const reset = h('button', { type: 'button', class: 'link', onclick: () => change({ own: {}, thinks: undefined, pace: undefined, prices: START.prices, serverUsd: undefined }) }, 'Hepsini başa al');
show(
  $('assumptions'),
  h('p', { class: 'small muted' }, 'Yayımlanmış kullanım verilerinden alınmış alışılmış değerler. Kendi sayılarınızı biliyorsanız yazın.'),
  fields.map((f) => h('label', {}, f.name, f.input, f.small)),
  h('label', { style: 'display:flex;gap:8px;align-items:center' }, thinks, h('span', { style: 'margin:0' }, 'Model cevaptan önce düşünsün')),
  h('p', { id: 'paceNote', class: 'small', hidden: true }),
  cardPrice.box,
  ownPrices,
  serverPrice.box,
  reset,
);

function assumptions(l: Load): void {
  for (const f of fields) {
    put(f.input, String(Number((l[f.key] / (f.times?.(state.purpose) ?? 1)).toFixed(f.digits ?? 0))));
    f.name.textContent = f.label(state.purpose);
    f.small.textContent = f.hint(l);
  }
  thinks.checked = l.thinking > 0;
  $('paceNote').hidden = !state.pace;
  $('paceNote').textContent = state.pace ? `Kendi ölçümünüz kullanılıyor: adımlar hesabın ${num(state.pace, 2)} katı sürüyor.` : '';
  const own = [state.own, state.prices.buy, state.prices.rent].some((x) => Object.keys(x).length > 0);
  reset.hidden = !own && state.thinks === undefined && !state.pace && state.serverUsd === undefined;
}

const slide = $<HTMLInputElement>('peopleSlide');
const people = $<HTMLInputElement>('people');
people.oninput = () => {
  const v = within(people.value, 1, MOST_PEOPLE);
  if (v !== undefined) change({ people: Math.round(v) });
};
people.onblur = () => (people.value = String(state.people));
slide.oninput = () => change({ people: Math.max(1, slid(Number(slide.value))) });
$('ask').onsubmit = (e) => e.preventDefault();

const search = $<HTMLInputElement>('words');
/** What stays under the search while nothing is searched. */
let standing = '';
let typing = 0;
let asked = 0;
const pick = (id: string) => {
  $('found').hidden = true;
  search.value = '';
  $('modelNote').textContent = standing;
  change({ model: id });
};
search.oninput = () => {
  clearTimeout(typing);
  const q = search.value.trim();
  if (q.length < 2) return void ($('found').hidden = true);
  typing = window.setTimeout(async () => {
    const mine = ++asked;
    $('modelNote').textContent = 'Aranıyor…';
    const list = await find(q).catch(() => undefined);
    if (mine !== asked) return;
    const exact = /^[\w.-]+\/[\w.-]+$/.test(q) && !list?.some((m) => m.id === q) ? [{ id: q, paramsB: undefined }] : [];
    const all = [...exact, ...(list ?? [])];
    $('found').hidden = all.length === 0;
    show($('found'), all.map((m) => h('li', {}, h('button', { type: 'button', onclick: () => pick(m.id) }, m.id, m.paramsB ? h('small', {}, parameters(m.paramsB)) : undefined))));
    $('modelNote').textContent = all.length ? standing : list ? 'Bu adla bir model bulunamadı.' : 'Arama kaynağına şu an ulaşılamıyor.';
  }, 350);
};

// --- the answer -------------------------------------------------------------------------------------------------------
const pay = segments('pay', 'Satın al ya da kirala', [{ value: 'buy', title: 'Satın al' }, { value: 'rent', title: 'Kirala' }], state.pay, (value) => change({ pay: value }));
const back = h('button', { type: 'button', class: 'link', onclick: () => change({ card: undefined, cards: undefined, ...(state.mode === 'own' ? { mode: 'advise' as const } : {}) }) }, 'Öneriye dön');
const share = h('button', { type: 'button', class: 'link', onclick: () => void navigator.clipboard.writeText(location.href).then(() => {
  share.textContent = 'Bağlantı kopyalandı';
  setTimeout(() => (share.textContent = 'Bağlantıyı kopyala'), 2500);
}) }, 'Bağlantıyı kopyala');
show($('controls'), h('div', {}, h('span', {}, 'Kart sayısı'), count.box), h('div', {}, pay), h('div', {}, back, share));

function headline(ready: Ready | undefined): void {
  if (trouble) {
    const p = PROBLEM[trouble];
    return show($('headline'), h('span', { class: 'badge short' }, h('i', { 'aria-hidden': 'true' }, '!'), 'Olmadı'), h('h2', {}, p.title), h('p', {}, p.text), h('p', { style: 'margin-top:10px' }, h('button', { type: 'button', class: 'chip', onclick: () => void read() }, 'Yeniden dene')));
  }
  if (!app.view) return;
  const x = headlineOf(state, app.view);
  const v = x.verdict && VERDICT[x.verdict];
  const say = [
    h('div', {}, v && h('span', { class: `badge ${x.verdict}` }, h('i', { 'aria-hidden': 'true' }, v.icon), v.title), h('span', { class: 'small muted', style: 'margin-left:10px' }, `${nameOf(app.answer?.model.id ?? '')} · ${PURPOSE[state.purpose].title.toLocaleLowerCase('tr-TR')}`)),
    h('h2', {}, x.title),
    h('p', {}, x.text),
    x.fix !== undefined && ready && h('p', { style: 'margin-top:12px' }, h('button', { type: 'button', class: 'main', onclick: () => {
      change({ card: ready.view.shown.card.id, cards: x.fix as number });
      count.more.focus();
    } }, `${num(x.fix)} karta çıkar${x.fixUsd === undefined ? '' : ` (${usd(x.fixUsd)}${state.pay === 'rent' ? '/ay' : ''})`}`)),
  ];
  // Told again, to those who listen to it too, only when it says something else.
  const key = JSON.stringify([x, state.model, state.purpose, state.pay]);
  if ($('headline').dataset.key === key) return;
  $('headline').dataset.key = key;
  show($('headline'), say);
}

// --- the moving picture ------------------------------------------------------------------------------------------------
const counters = { writing: h('dd', {}, '0'), waiting: h('dd', {}, '0'), used: h('dd', {}, '%0') };
show($('counters'), h('div', {}, h('dt', {}, 'Şu an yazılan cevap'), counters.writing), h('div', {}, h('dt', {}, 'Sırada bekleyen'), counters.waiting), h('div', {}, h('dt', {}, 'Dolu konuşma belleği'), counters.used));
const stage = stageOf($<HTMLCanvasElement>('stage'), (c) => {
  counters.writing.textContent = num(c.writing);
  counters.waiting.textContent = num(c.waiting);
  counters.used.textContent = percent(c.used);
});
const screen = screenOf($('screen'));
let calm = false;
const pause = $('pause');
const pauseText = () => (pause.textContent = stage.moving() ? 'Durdur' : 'Oynat');
pause.onclick = () => {
  screen.pause(!stage.toggle());
  pauseText();
};
pauseText();
show($('screenPace'), segments('calm', 'Hangi an', [{ value: 'busy', title: 'En yoğun an' }, { value: 'calm', title: 'Çoğu zaman' }], 'busy', (v) => {
  calm = v === 'calm';
  shownScreen();
}));

let playing = '';
let later = 0;
function shownScreen(): void {
  const shown = app.view?.shown;
  const usual = shown?.service?.usual;
  $('screenPace').hidden = !usual?.settles;
  const l = app.view?.load as Load;
  if (usual) screen.play(usual.settles ? { purpose: state.purpose, firstS: usual.firstS, thinking: l.thinking, tokS: calm ? usual.usualTokS : usual.tokS } : { purpose: state.purpose, never: true }, stage.moving());
}
function scene(ready: Ready | undefined): void {
  const shown = ready?.view.shown;
  const service = shown?.service;
  $('scene').hidden = !service;
  if (!ready || !shown || !service) {
    playing = '';
    return;
  }
  const l = ready.view.load;
  const { fleet } = service;
  const key = JSON.stringify([ready.answer.model.id, shown.card.id, fleet.way.tp, fleet.way.cache, fleet.copies, l, state.pace]);
  if (key === playing) return;
  playing = key;
  clearTimeout(later);
  // While a slider moves the picture waits; a new one starts when it rests.
  later = window.setTimeout(() => {
    const narrow = $('stage').clientWidth < 600;
    const t = trafficOf(service as Service, l, narrow ? { copies: 4, figures: 2500 } : { copies: 8, figures: 4000 });
    const way = shown.card.ways.find((w) => w.tp === fleet.way.tp && w.cache === fleet.way.cache) as (typeof shown.card.ways)[number];
    stage.play(t, { card: shown.card.name, tp: way.tp, model: way.weights / shown.card.memory, work: way.kept / shown.card.memory });
    const say = sceneOf(t, shown as Shown & { service: Service });
    $('sceneTitle').textContent = say.title;
    $('sceneNote').textContent = say.text;
    $('stage').setAttribute('aria-label', `${num(l.people)} kişinin istekleri ${num(shown.cards)} adet ${shown.card.name} kartına geliyor; en yoğun anda aynı anda ${num(service.usual.settles ? service.usual.most * fleet.copies : service.usual.hold * fleet.copies)} cevap yazılıyor.`);
    shownScreen();
  }, 180);
}

// --- everything together ----------------------------------------------------------------------------------------------
let tab = TABS[0] as (typeof TABS)[number];
function tabs(): void {
  show(
    $('tabs'),
    TABS.map((t) =>
      h('button', { type: 'button', role: 'tab', id: `tab-${t.id}`, 'aria-selected': String(t === tab), tabindex: t === tab ? 0 : -1, 'aria-controls': 'panel', onclick: () => open(t), onkeydown: (e: KeyboardEvent) => {
        const by = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
        if (by) open(TABS[(TABS.indexOf(t) + by + TABS.length) % TABS.length] as typeof t, true);
      } }, t.title),
    ),
  );
}
function open(t: typeof tab, focus = false): void {
  tab = t;
  tabs();
  if (focus) $(`tab-${t.id}`).focus();
  panel(ready());
}
function panel(r: Ready | undefined): void {
  $('more').hidden = !r;
  if (!r) return;
  const p = $('panel');
  if (p.dataset.tab !== tab.id) {
    p.dataset.tab = tab.id;
    delete p.dataset.built;
    show(p);
  }
  p.setAttribute('aria-labelledby', `tab-${tab.id}`);
  tab.draw(p, r);
}

const ready = (): Ready | undefined => (app.answer && app.view?.shown ? (app as Ready) : undefined);

function bar(shown: Shown | undefined): void {
  const el = $('bar');
  el.hidden = !shown;
  if (!shown) return;
  const v = VERDICT[shown.service?.verdict ?? 'short'];
  show(el, h('span', {}, `${num(shown.cards)} × ${shown.card.name}`), h('span', { class: `badge ${shown.service?.verdict ?? 'short'}` }, h('i', { 'aria-hidden': 'true' }, v.icon), v.title), h('span', {}, state.pay === 'buy' ? usd(shown.buyUsd) : shown.rentUsd === undefined ? '' : `${usd(shown.rentUsd)}/ay`));
}

function toPrices(): void {
  $<HTMLDetailsElement>('assume').open = true;
  cardPrice.input.scrollIntoView({ block: 'center' });
  cardPrice.input.focus();
  cardPrice.input.select();
}

function draw(): void {
  $('purposeText').textContent = PURPOSE[state.purpose].text;
  modelRows();
  put(people, String(state.people));
  if (document.activeElement !== slide) slide.value = String(Math.round((Math.log10(state.people) / TOP) * SLIDE));
  for (const [name, value] of [['mode', state.mode], ['purpose', state.purpose], ['pay', state.pay]] as const) {
    const input = document.querySelector<HTMLInputElement>(`input[name=${name}][value=${value}]`);
    if (input) input.checked = true;
  }
  if (!app.answer) {
    modeMore();
    return headline(undefined);
  }
  app.view = viewOf(state, app.answer, app.rate(app.answer));
  const { shown } = app.view;
  if (shown) for (const s of [count, ownCount]) s.set(shown.cards);
  modeMore();
  assumptions(app.view.load);
  for (const x of [cardPrice.box, serverPrice.box, ownPrices]) x.hidden = !shown;
  if (shown) prices(app.view as View & { shown: Shown });
  headline(ready());
  $('controls').hidden = !shown;
  back.hidden = !shown || (state.cards === undefined && state.card === undefined && state.mode !== 'own');
  show($('tiles'), shown?.service && tilesOf(state, app.view, shown as Shown & { service: Service }).map((t) => h('div', { class: 'tile' }, h('span', {}, t.label), h('b', {}, t.value), h('p', {}, t.text), t.prices && h('button', { type: 'button', class: 'link small', onclick: toPrices }, 'Fiyatları değiştir'))));
  show($('notes'), shown && notesOf(state, app.answer, app.view, shown).map((t) => h('li', {}, t)));
  scene(ready());
  panel(ready());
  bar(shown);
}

let due = 0;
/** At most once for each picture of the screen, however fast a slider moves. */
function schedule(): void {
  cancelAnimationFrame(due);
  due = requestAnimationFrame(() => setTimeout(draw));
}

function change(patch: Partial<State>): void {
  const next: State = { ...state, ...patch };
  // A choice that is taken back is as if it had never been made.
  for (const k of Object.keys(next) as (keyof State)[]) if (next[k] === undefined) delete next[k];
  const other = next.model !== state.model;
  if (patch.mode && patch.mode !== state.mode) {
    delete next.cards;
    if (patch.mode !== 'own' && !patch.card) delete next.card;
  }
  // Another card, or another model, begins with what is enough of it.
  if ((other || (patch.card && patch.card !== app.view?.shown?.card.id)) && patch.cards === undefined && next.mode !== 'own') delete next.cards;
  // A measurement belongs to the model and the card it was made on.
  if (other || (patch.card && patch.card !== app.view?.shown?.card.id)) if (patch.pace === undefined) delete next.pace;
  state = next;
  app.state = next;
  history.replaceState(null, '', `#${addressOf(state)}`);
  if (other) void read();
  else schedule();
}

/** Reads the model chosen; the answer of the one before stays, dimmed, until then. */
async function read(): Promise<void> {
  const id = state.model;
  if (!id) return;
  reading = id;
  trouble = undefined;
  $('verdict').classList.add('waiting');
  delete $('headline').dataset.key;
  show($('headline'), h('p', { class: 'muted' }, `${nameOf(id)} okunuyor… Dosyalarının başlıkları canlı okunduğu için ilk seferinde birkaç saniye sürer.`));
  schedule();
  try {
    const a = await app.model(id);
    if (reading !== id) return;
    app.answer = a;
  } catch (e) {
    if (reading !== id) return;
    trouble = e instanceof Failure ? e.problem : 'server';
    delete app.answer;
    delete app.view;
    for (const x of ['controls', 'scene', 'more', 'bar']) $(x).hidden = true;
    for (const x of ['tiles', 'notes']) show($(x));
  }
  $('verdict').classList.remove('waiting');
  schedule();
}

show($('purpose'), segments<Purpose>('purpose', 'Ne için kullanılacak', (Object.keys(PURPOSE) as Purpose[]).map((value) => ({ value, title: PURPOSE[value].title })), state.purpose, (value) => change({ purpose: value, own: {} })), h('p', { class: 'small muted', id: 'purposeText' }));
show($('modelOrder'), segments<Order>('order', 'Modellerin sırası', (Object.keys(ORDER) as Order[]).map((value) => ({ value, title: ORDER[value] })), order, (value) => ((order = value), modelRows())));
$('modelMore').onclick = () => ((few = false), modelRows());
show($('mode'), segments<Mode>('mode', 'Kart seçimi', [{ value: 'advise', title: 'Siz önerin' }, { value: 'own', title: 'Kartım var' }, { value: 'budget', title: 'Bütçem var' }], state.mode, (value) => change({ mode: value })));
tabs();
addEventListener('hashchange', () => {
  const next = stateOf(location.hash);
  if (addressOf(next) === addressOf(state)) return;
  const other = next.model !== state.model;
  state = next;
  app.state = next;
  if (other) void read();
  else schedule();
});
let width = innerWidth;
addEventListener('resize', () => {
  if (innerWidth === width) return;
  width = innerWidth;
  schedule();
});

schedule();
if (state.model) void read();
suggestions().then(
  (s) => {
    app.suggestions = s;
    if (s.partly.length) standing = `${s.partly.join(' ve ')} şu an tam cevap vermiyor: liste eksik olabilir. Bir saat içinde yeniden denenir.`;
    $('modelNote').textContent = standing;
    rules(s);
    if (!state.model) change({ model: (s.downloaded.find((m) => !m.unreadable) ?? s.downloaded[0] as Proposed).id });
    else schedule();
  },
  (e: unknown) => {
    $('modelNote').textContent = 'Model listesine şu an ulaşılamıyor. Modelin tam adını biliyorsanız yukarıya yazın (yayıncı/model).';
    if (!state.model) {
      trouble = e instanceof Failure ? e.problem : 'server';
      schedule();
    }
  },
);
status().then(
  (s) => {
    app.status = s;
    schedule();
  },
  () => {},
);
