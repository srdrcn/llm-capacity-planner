/** The parts below the answer: why, growth, every card, other models, one's own data, the technical side. */
import { costOf, curveOf, optionOf, ranked, type Service } from '../../sizing/advice';
import type { CardAnswer, ModelAnswer } from '../../web/model';
import { startCommand, testCommand, type Test } from '../command';
import { paceFrom, readPrinted, testOf } from '../measure';
import { cardKey, MOST_PEOPLE, ownWithin, OWN_KEYS, within, type OwnKey, type State } from '../state';
import { day, engineText, fast, FORMAT, gb, moment, modelLine, nameOf, NO_USAGE, num, obstacleText, percent, PROBLEM, range, reasonsOf, recipeText, rough, startText, TERMS, usageText, usd, whyNot, type Reason } from '../text';
import { ownFrom, usageOf } from '../usage';
import { countOf, growthOf, MONTH, viewOf, type Shown, type View } from '../view';
import { Failure, type App, type Trouble } from './app';
import { chartOf } from './chart';
import { h, hideTip, show, showTip, type Child } from './dom';

export type Ready = App & { answer: ModelAnswer; view: View & { shown: Shown } };
interface Tab {
  id: string;
  title: string;
  draw(panel: HTMLElement, app: Ready): void;
}

const working = (app: Ready): (Shown & { service: Service }) | undefined => (app.view.shown.service ? (app.view.shown as Shown & { service: Service }) : undefined);
const nothing = () => h('p', { class: 'muted' }, 'Bu kartlar işi yapamadığı için büyüme hesaplanamıyor. “Kartlar” bölümünden yeten bir kart seçin.');
const link = (text: string, href: string) => h('a', { href, target: '_blank', rel: 'noopener' }, text);
const copyButton = (text: string) => {
  const b = h('button', { type: 'button', class: 'chip', onclick: () => void navigator.clipboard.writeText(text).then(() => (b.textContent = 'Kopyalandı')) }, 'Kopyala');
  return b;
};

// --- why ----------------------------------------------------------------------------------------------------------------
function memoryBar(parts: NonNullable<Reason['memory']>): Child {
  const whole = parts.reduce((a, p) => a + p.bytes, 0);
  const drawn = parts.filter((p) => p.bytes > 0);
  const text = (p: (typeof parts)[number]) => `${p.label}: ${gb(p.bytes)} (${percent(p.bytes / whole)})`;
  return [
    h(
      'div',
      { class: 'bar', role: 'img', 'aria-label': `Bir kartın belleği: ${drawn.map(text).join(', ')}` },
      drawn.map((p) => h('div', { class: p.kind, style: `flex:${p.bytes / whole} 1 0`, onpointermove: (e: PointerEvent) => showTip(e.clientX, e.clientY, h('b', {}, gb(p.bytes)), h('span', {}, p.label)), onpointerleave: hideTip })),
    ),
    h('ul', { class: 'legend' }, drawn.map((p) => h('li', {}, h('i', { class: `key ${p.kind}` }), text(p)))),
  ];
}

const why: Tab = {
  id: 'neden',
  title: 'Neden?',
  draw(panel, app) {
    const shown = working(app);
    const reasons = shown ? reasonsOf(app.state, app.view, app.answer, shown) : whyNot(app.state, app.view, app.answer, app.view.shown);
    show(panel, h('ol', { class: 'why' }, reasons.map((r) => h('li', {}, h('h3', {}, r.title), h('p', {}, r.text), r.memory && memoryBar(r.memory)))));
  },
};

// --- growth ---------------------------------------------------------------------------------------------------------------
const growth: Tab = {
  id: 'buyume',
  title: 'Büyürse',
  draw(panel, app) {
    const shown = working(app);
    if (!shown) return show(panel, nothing());
    const { load, slower } = app.view;
    const ways = app.rate(app.answer)(shown.card, load);
    const width = Math.max(300, Math.min(900, panel.clientWidth || 640));
    show(
      panel,
      h('p', {}, `${num(shown.cards)} adet ${shown.card.name} kaldıkça, kişi sayısı arttığında herkesin aldığı hız böyle düşer:`),
      chartOf({ points: curveOf(shown.service.fleet, load, slower), people: load.people, least: load.tokS, purpose: app.state.purpose }, width),
      h(
        'table',
        { class: 'fold' },
        h('caption', {}, 'Büyüdükçe aynı karttan kaç tane gerekir (rahat olacak kadar)'),
        h('thead', {}, h('tr', {}, h('th', {}, 'Kişi'), h('th', { class: 'n' }, 'Kart'), h('th', { class: 'n' }, 'Satın alma'), h('th', { class: 'n' }, 'Aylık kira'))),
        h(
          'tbody',
          {},
          growthOf(shown.card, ways, load).map((g) =>
            h(
              'tr',
              {},
              h('td', {}, `${num(g.people)} kişi`, h('small', {}, g.times === 1 ? 'şimdi' : `${num(g.times, 1)} katı`)),
              h('td', { class: 'n', 'data-label': 'Kart' }, g.cards ? h('button', { type: 'button', class: 'link', 'aria-label': `${num(g.cards)} kart yap`, onclick: () => app.change({ card: shown.card.id, cards: g.cards as number }) }, num(g.cards)) : 'yetmiyor'),
              h('td', { class: 'n', 'data-label': 'Satın alma' }, g.buyUsd === undefined ? '—' : usd(g.buyUsd)),
              h('td', { class: 'n', 'data-label': 'Aylık kira' }, g.rentUsd === undefined ? '—' : usd(g.rentUsd)),
            ),
          ),
        ),
      ),
    );
  },
};

// --- cards ----------------------------------------------------------------------------------------------------------------
let allCards = false;
function cardRow(app: Ready, card: CardAnswer): { row: HTMLElement; usable: boolean } {
  const { load } = app.view;
  const ways = app.rate(app.answer)(card, load);
  const o = optionOf(card, ways, load, app.state.pay);
  const count = countOf(o);
  const chosen = app.view.shown.card.id === card.id;
  const pick = () => {
    const { cards: _, ...rest } = app.state;
    app.change({ ...rest, card: card.id, cards: undefined, ...(app.state.mode === 'budget' ? { mode: 'advise' } : {}) });
  };
  const { pay } = app.state;
  const each = pay === 'buy' ? `tanesi ${usd(card.priceUsd)}` : card.rent ? `saatte ${usd(card.rent.usual)}` : 'kiralayan bulunamadı';
  const name = h('td', {}, h('button', { type: 'button', class: 'link', 'aria-current': chosen ? 'true' : undefined, onclick: pick }, card.name), h('small', {}, `${num(card.memoryGB)} GB · ${each}${app.state.prices[pay][cardKey(card.id)] === undefined ? '' : ' (sizin fiyatınız)'}${card.soldIn > 1 ? ` · ${num(card.soldIn)} kartlık sunucuyla satılır` : ''}${card.partial && count ? ' · az denenmiş yol' : ''}${card.tried?.own ? ' · vLLM ekibi denedi' : ''}`));
  if (count === undefined) {
    const least = Math.min(...ways.map((r) => r.way.tp));
    const why = card.blocked === 'engine' || card.blocked === 'unmeasured' ? { why: card.blocked } : ways.length === 0 ? ({ why: 'fit' } as const) : { why: (ways.find((r) => r.way.tp === least) as (typeof ways)[number]).likely.limit };
    return { usable: false, row: h('tr', { class: chosen ? 'chosen' : undefined }, name, h('td', { colspan: 5 }, h('small', {}, obstacleText(why, load, app.state.purpose)))) };
  }
  const fleet = o.sure ?? o.likely;
  return {
    usable: true,
    row: h(
      'tr',
      { class: chosen ? 'chosen' : undefined },
      name,
      h('td', { class: 'n', 'data-label': 'Rahat' }, o.sure ? num(o.sure.cards) : '—'),
      h('td', { class: 'n', 'data-label': 'Ucu ucuna' }, o.likely ? num(o.likely.cards) : '—'),
      h('td', { class: 'n', 'data-label': 'Kişi' }, fleet ? range(fleet.sure, fleet.likely) : '—'),
      h('td', { class: 'n', 'data-label': 'Satın alma' }, usd(costOf(card, count, 'buy') as number)),
      h('td', { class: 'n', 'data-label': 'Aylık kira' }, card.rent ? usd(card.rent.usual * MONTH * count) : '—'),
    ),
  };
}

const cards: Tab = {
  id: 'kartlar',
  title: 'Kartlar',
  draw(panel, app) {
    const { load } = app.view;
    const list = app.view.cards.filter((c) => allCards || c.proposed || c.id === app.view.shown.card.id);
    const order = ranked(list.map((c) => optionOf(c, app.rate(app.answer)(c, load), load, app.state.pay))).map((o) => cardRow(app, o.card));
    show(
      panel,
      h('p', {}, `${num(load.people)} kişi için her karttan kaç tane gerekir, kaça gelir? ${app.state.pay === 'buy' ? 'Satın alması' : 'Kirası'} en ucuz olan üstte; bir karta dokununca yukarıdaki hesap ona döner.`),
      h(
        'div',
        { class: 'scroll' },
        h(
          'table',
          { class: 'fold' },
          h('thead', {}, h('tr', {}, h('th', {}, 'Kart'), h('th', { class: 'n' }, 'Rahat'), h('th', { class: 'n' }, 'Ucu ucuna'), h('th', { class: 'n' }, 'Baktığı kişi'), h('th', { class: 'n' }, 'Satın alma'), h('th', { class: 'n' }, 'Aylık kira'))),
          h('tbody', {}, [...order.filter((r) => r.usable), ...order.filter((r) => !r.usable)].map((r) => r.row)),
        ),
      ),
      h('p', { style: 'margin-top:12px' }, h('button', { type: 'button', class: 'chip', 'aria-pressed': String(allCards), onclick: () => ((allCards = !allCards), cards.draw(panel, app)) }, allCards ? 'Yalnızca önerilenleri göster' : `Bütün kartları göster (${num(app.view.cards.length)})`)),
      h('p', { class: 'small muted' }, 'Yalnızca NVIDIA kartları hesaplanır. Öneriye en az 40 GB bellekli, 2022’den bu yana çıkan nesillerin sunucu ve iş istasyonu kartları girer. Oyuncu kartları, eski nesiller, Çin pazarı için yapılanlar ve aynı kartın yavaş (Max-Q) hâli önerilmez; hepsi “Bütün kartları göster” ile listede görünür ve seçilebilir.'),
      h('p', { class: 'small muted' }, 'Satın alma, kartların liste fiyatı ile onları taşıyacak sunucuların kabaca bedelidir; mağazalar liste fiyatından fazlasını isteyebilir. Kira, bu kartı veren firmaların fiyatlarının ortasıdır; ayda 730 saat sayılır. Kendi teklifinizi “Varsayımları değiştir” bölümüne yazabilirsiniz.'),
    );
  },
};

// --- models ---------------------------------------------------------------------------------------------------------------
const compared = new Map<string, ModelAnswer | Trouble | undefined>();
let comparing = 0;
/** Models of each list in the comparison. */
let perList = 3;
/** Reads the models of the comparison, two at a time, and shows each as it comes. */
async function compare(app: Ready, ids: string[], again: () => void): Promise<void> {
  const mine = ++comparing;
  const waiting = ids.filter((id) => !compared.has(id) || typeof compared.get(id) === 'string');
  const next = async (): Promise<void> => {
    const id = waiting.shift();
    if (id === undefined || mine !== comparing) return;
    compared.set(id, undefined);
    try {
      compared.set(id, await app.model(id));
    } catch (e) {
      compared.set(id, e instanceof Failure ? e.problem : 'server');
    }
    again();
    return next();
  };
  await Promise.all([next(), next()]);
}

const models: Tab = {
  id: 'modeller',
  title: 'Modeller',
  draw(panel, app) {
    const s = app.suggestions;
    if (!s) return show(panel, h('p', { class: 'muted' }, 'Model listesine şu an ulaşılamıyor.'));
    const listed = [...s.downloaded.slice(0, perList), ...s.newest.slice(0, perList)].flatMap((m) => (m.unreadable ? [] : [m.id]));
    const ids = [...new Set([app.state.model as string, ...(app.answer.model.lighter ?? []).map((l) => l.id), ...listed])];
    const { shown, load } = app.view;
    const again = () => {
      if (panel.dataset.tab === 'modeller') models.draw(panel, app);
    };
    compared.set(app.state.model as string, app.answer);
    if (ids.some((id) => !compared.has(id))) void compare(app, ids, again);
    const row = (id: string) => {
      const a = compared.get(id);
      const chosen = id === app.state.model;
      const name = h('td', {}, h('button', { type: 'button', class: 'link', onclick: () => app.change({ model: id }) }, nameOf(id)), typeof a === 'object' && h('small', {}, modelLine(a.model)));
      const attrs = { class: chosen ? 'chosen' : undefined };
      if (a === undefined) return h('tr', attrs, name, h('td', { colspan: 4 }, h('small', {}, 'okunuyor…')));
      if (typeof a === 'string') return h('tr', attrs, name, h('td', { colspan: 4 }, h('small', {}, PROBLEM[a].title)));
      const { card: _, cards: __, ...rest } = app.state;
      const v = viewOf({ ...rest, model: id, mode: 'advise' }, a, app.rate(a));
      const mine = viewOf({ ...rest, model: id, mode: 'own', card: shown.card.id, cards: shown.cards }, a, app.rate(a)).shown as Shown;
      const best = v.shown;
      return h(
        'tr',
        attrs,
        name,
        h('td', { class: 'whole', 'data-label': 'En ucuz çözüm' }, best && v.best ? [`${num(best.cards)} × ${best.card.name}`] : 'önerilen kartlarla olmuyor'),
        h('td', { class: 'n', 'data-label': app.state.pay === 'buy' ? 'Bedel' : 'Aylık kira' }, best ? (app.state.pay === 'buy' ? usd(best.buyUsd) : best.rentUsd === undefined ? '—' : usd(best.rentUsd)) : '—'),
        h('td', { class: 'n', 'data-label': 'Yoğun anda hız' }, best?.service?.usual.settles ? `${fast(best.service.usual.tokS, app.state.purpose)}/sn` : '—'),
        h('td', { class: 'n', 'data-label': `${num(shown.cards)} × ${shown.card.name}` }, mine.service ? `${range(mine.service.fleet.sure, mine.service.fleet.likely)} kişi` : 'sığmaz'),
      );
    };
    show(
      panel,
      h('p', {}, `Aynı iş (${num(load.people)} kişi) başka modellerle ne ister? Son sütun, şu an seçili kartlarla kaç kişiye yetişeceğini söyler. Modele dokununca bütün hesap ona döner.`),
      h(
        'div',
        { class: 'scroll' },
        h(
          'table',
          { class: 'fold' },
          h('thead', {}, h('tr', {}, h('th', {}, 'Model'), h('th', {}, 'En ucuz çözüm'), h('th', { class: 'n' }, app.state.pay === 'buy' ? 'Bedel' : 'Aylık kira'), h('th', { class: 'n' }, 'Yoğun anda hız'), h('th', { class: 'n' }, `${num(shown.cards)} × ${shown.card.name}`))),
          h('tbody', {}, ids.map(row)),
        ),
      ),
      perList < s.newest.length && h('p', { style: 'margin-top:12px' }, h('button', { type: 'button', class: 'chip', onclick: () => ((perList = s.newest.length), models.draw(panel, app)) }, 'Daha fazla model')),
      h('p', { class: 'small muted' }, 'Büyük model daha zor işleri yapar, ama daha pahalıdır. Hangisinin yettiğini en iyi kendi sorularınızla denersiniz.'),
    );
  },
};

// --- one's own data -------------------------------------------------------------------------------------------------------
const OWN_NAMES: Record<OwnKey, string> = {
  perHour: 'Kişi başı istek (en yoğun saatte)',
  prompt: 'Bir isteğin uzunluğu (token)',
  cached: 'Daha önce okunmuş payı',
  answer: 'Cevabın uzunluğu (token)',
  longest: 'En uzun istek (token)',
  tokS: 'En düşük hız (token/sn)',
  promptSpread: 'İstek uzunluklarının dağılımı',
  answerSpread: 'Cevap uzunluklarının dağılımı',
};

const startOf = (app: Ready, shown: Shown & { service: Service }) => startCommand(app.answer.model, app.view.load, shown.service.fleet.way, shown.card.start);
const commands = (app: Ready, shown: Shown & { service: Service }, test: Test) => `${startOf(app, shown)}\n${testCommand(app.answer.model, test, shown.card.start)}`;

const own: Tab = {
  id: 'verim',
  title: 'Kendi verim',
  draw(panel, app) {
    const shown = working(app);
    const test = shown && testOf(app.view.load, shown.service.usual.settles ? shown.service.usual.most : shown.service.usual.hold);
    // Built once: what was typed stays while the rest of the page changes.
    if (panel.dataset.built === 'verim') {
      const command = panel.querySelector('#command');
      if (command && shown && test) command.textContent = commands(app, shown, test);
      return;
    }
    panel.dataset.built = 'verim';
    const found = h('div', { role: 'status' });
    const choose = async (e: Event) => {
      const input = e.target as HTMLInputElement;
      const text = await input.files?.[0]?.text();
      // Forgotten once it is read: the same file, corrected, can then be chosen again.
      input.value = '';
      if (text !== undefined) read(text);
    };
    const read = (text: string) => {
      const u = usageOf(text);
      if (typeof u === 'string') return show(found, h('p', { class: 'found-box' }, NO_USAGE[u]));
      const table = h('tbody');
      const people = h('input', { type: 'number', inputmode: 'numeric', min: 1, id: 'recorded', oninput: () => draw() });
      people.value = u.people === undefined ? '' : String(u.people);
      const taken = () => ownFrom(u, within(people.value, 1, MOST_PEOPLE));
      const draw = () => {
        const own = taken();
        show(table, OWN_KEYS.filter((k) => own[k] !== undefined).map((k) => h('tr', {}, h('td', {}, OWN_NAMES[k]), h('td', { class: 'n' }, k === 'cached' ? percent(own[k] as number) : num(own[k] as number, 2)))));
      };
      draw();
      show(
        found,
        h(
          'div',
          { class: 'found-box' },
          h('p', {}, h('b', {}, usageText(u))),
          u.busiest !== undefined && h('label', { class: 'recorded' }, 'Bu kayıt kaç kişinin kullanımı?', people, h('small', {}, u.people === undefined ? 'Dosyada kişi adı yok; bilirseniz yazın.' : 'Dosyadaki kişi ya da anahtar sayısı; yanlışsa düzeltin.')),
          h('table', {}, table),
          h('p', { class: 'muted', style: 'margin:12px 0 0' }, 'Buradan yalnızca alışkanlıklar alınır; kaç kişi için kart arandığını “Kaç kişi kullanacak?” sorusu belirler.'),
          h('p', { style: 'margin:12px 0 0' }, h('button', { type: 'button', class: 'main', onclick: () => app.change({ own: { ...(app.state.own.tokS === undefined ? {} : { tokS: app.state.own.tokS }), ...taken() } }) }, 'Hesapta bunları kullan')),
        ),
      );
    };
    const paste = h('textarea', { id: 'printed', spellcheck: 'false', placeholder: 'Komutun yazdığı tabloyu buraya yapıştırın (Successful requests … Median TPOT …)' });
    const outcome = h('div', { role: 'status' });
    const measured = () => {
      const now = working(app);
      const p = readPrinted(paste.value);
      if (!p || !now) return show(outcome, h('p', { class: 'found-box' }, 'Tabloda aranan satırlar bulunamadı: Successful requests, Maximum request concurrency, Total input tokens, Total generated tokens, Median TPOT (ms).'));
      const pace = paceFrom(p, now.service.fleet.way);
      const taken = within(pace, 0.2, 5) as number;
      if (Math.abs(taken - pace) > 1e-9) return show(outcome, h('p', { class: 'found-box' }, `Ölçülen süre hesabın ${num(pace, 1)} katı. Bu kadar büyük bir fark, ölçümün başka bir model, kart ya da ayarla yapıldığını düşündürüyor; kullanmıyoruz.`));
      show(
        outcome,
        h(
          'div',
          { class: 'found-box' },
          h('p', {}, h('b', {}, `Token başına ${num(p.wordMs, 1)} ms ölçtünüz; hesap ${num(p.wordMs / pace, 1)} ms diyordu.`), ` Gerçek süre hesabın ${num(pace, 2)} katı.`),
          h('button', { type: 'button', class: 'main', onclick: () => app.change({ pace: Number(pace.toFixed(3)) }) }, 'Hesabı buna göre ayarla'),
        ),
      );
    };
    show(
      panel,
      h('p', {}, 'Hesabı en çok sizin kendi verileriniz keskinleştirir. Dosyalar yalnızca tarayıcınızda okunur, hiçbir yere gönderilmez.'),
      h('h3', {}, '1. Kullanım kaydınız varsa'),
      h('p', {}, 'Şimdi kullandığınız yapay zekâ hizmetinin ya da ağ geçidinin (LiteLLM, OpenAI, Anthropic, Langfuse…) kullanım dökümünü seçin: CSV, JSON ya da JSONL. Kim, ne zaman, kaç token yeter; mesajların içeriği gerekmez. Saatlik ya da günlük toplamlar da olur, istek sayısını da veriyorlarsa.'),
      h('p', {}, h('label', { class: 'chip pick' }, 'Dosya seç', h('input', { type: 'file', accept: '.csv,.json,.jsonl,.txt,.tsv', 'aria-label': 'Kullanım kaydı dosyası', onchange: choose }))),
      found,
      h('h3', {}, '2. Kartı bir saatliğine deneyebiliyorsanız'),
      h('p', {}, 'Almadan önce aynı kartı kiralayıp vLLM’in kendi hız testini çalıştırın. Önce ilk satırı, sunucu açılınca başka bir pencerede ikinciyi çalıştırın; yazdığı tabloyu aşağıya yapıştırın. Hesap bundan sonra sizin sunucunuzun gerçek hızıyla yapılır.'),
      shown && test && h('pre', { id: 'command' }, commands(app, shown, test)),
      paste,
      h('p', { style: 'margin-top:8px' }, h('button', { type: 'button', class: 'chip', onclick: measured }, 'Ölçümü oku')),
      outcome,
    );
  },
};

// --- the technical side ---------------------------------------------------------------------------------------------------
const technical: Tab = {
  id: 'teknik',
  title: 'Teknik',
  draw(panel, app) {
    const { answer, status } = app;
    const { model } = answer;
    const shown = working(app);
    const way = shown?.service.fleet.way;
    const facts: [string, Child][] = [
      ['Model', [link(model.id, model.page), ` · ${modelLine(model)}. Bir kelime bunun ${rough(model.activeB)} milyar parametresinden geçer.`]],
      ['Dosyaları', `${num(model.filesGB, 1)} GB, ${FORMAT[model.format] ?? model.format}${model.maxTokens ? `; en çok ${num(model.maxTokens)} token okur` : ''}.${model.asked === model.id ? '' : nameOf(model.asked).toLowerCase() === nameOf(model.id).toLowerCase() ? ` Seçtiğiniz ${model.asked}, bu sitede ${model.id} adıyla duruyor.` : ` ${model.asked} yerine yayıncısının bu sürümü alındı.`}`],
      ['Çalıştıran yazılım', engineText(model)],
      ...(model.recipe ? ([['vLLM ekibinin denemesi', [link('Tarif sayfası', model.recipe.page), `. ${recipeText(model.recipe, app.view.shown.card)}`]]] as [string, Child][]) : []),
      ...(shown && way
        ? ([
            ['Kart', `${shown.card.name}, ${num(shown.card.memoryGB)} GB; bir sunucuda en çok ${num(shown.card.perServer)} tane; ${num(shown.card.powerW)} W. Süreler ${shown.card.measured?.own ? 'bu kartın kendi ölçümlerinden' : `${shown.card.measured?.name} ölçümlerinden oranlanarak`} alındı.`],
            ['Bir kopya', `${num(way.tp)} kart; adım başına en çok ${num(way.stepTokens)} token, aynı anda en çok ${num(way.requests)} istek (vLLM’in kendi ayarları). Belleğe aynı anda ${num(shown.service.usual.hold)} konuşma sığıyor.`],
          ] as [string, Child][])
        : []),
    ];
    show(
      panel,
      shown && way && [
        h('h3', { style: 'margin-top:0' }, 'Başlatma komutu'),
        h('pre', {}, startOf(app, shown)),
        h('p', {}, copyButton(startOf(app, shown))),
        h('p', { class: 'small muted' }, startText(model, shown.card, shown.service.fleet.copies)),
      ],
      h('h3', {}, 'Bu hesapta kullanılanlar'),
      h('dl', {}, facts.map(([k, v]) => [h('dt', {}, k), h('dd', {}, v)])),
      status && status.accuracy.length > 0 && [
        h('h3', {}, 'Hesap ne kadar tutuyor?'),
        h('p', {}, 'Başkalarının gerçek sunucularda ölçüp yayımladığı kelime başına süreler, bu hesapla karşılaştırılıyor. Bu ölçümler hesabı yapmakta kullanılmaz; karşılaştırma arka planda her gün yenilenir.'),
        h(
          'table',
          { class: 'fold' },
          h('thead', {}, h('tr', {}, h('th', {}, 'Ölçen'), h('th', { class: 'n' }, 'Ölçüm'), h('th', { class: 'n' }, 'Tipik fark'), h('th', { class: 'n' }, 'On ölçümün sekizinde'), h('th', { class: 'n' }, 'Tarih'))),
          h('tbody', {}, status.accuracy.map((a) => h('tr', {}, h('td', {}, link(a.site, a.page), h('small', {}, `${num(a.models)} model, ${num(a.cards)} kart`)), h('td', { class: 'n', 'data-label': 'Ölçüm' }, num(a.runs)), h('td', { class: 'n', 'data-label': 'Tipik fark' }, percent(a.typical)), h('td', { class: 'n', 'data-label': 'On ölçümün sekizinde' }, `en çok ${percent(a.wide)}`), h('td', { class: 'n', 'data-label': 'Tarih' }, day(a.on))))),
        ),
        h('p', { class: 'small muted', style: 'margin-top:10px' }, 'İlk kelimenin gelme süresi bundan daha zor tahmin edilir; o yüzden kabaca okuyun. Taslak modelle hızlandırma (speculative decoding) hesapta yoktur: açılırsa kelimeler çoğu modelde 1,2–2 kat daha hızlı gelir.'),
      ],
      h('h3', {}, 'Bilgiler nereden geliyor?'),
      h(
        'dl',
        {},
        h('dt', {}, 'Model'), h('dd', {}, `Dosyaları her seferinde canlı okunur: ${status?.models.join(', olmazsa ') ?? model.source}. Ağırlıkların boyu dosyaların kendi başlığından gelir.`),
        h('dt', {}, 'Bir adımın süresi'), h('dd', {}, link('NVIDIA AISim', 'https://github.com/ai-dynamo/aisimulate'), ` (Apache-2.0) ölçüm tabloları: vLLM ${answer.kernels.engine}, ${day(answer.kernels.published)}. Yenisi çıkınca kendiliğinden denenir; ölçülmüş sunucularda daha kötü sonuç vermiyorsa kullanılır.`),
        h('dt', {}, 'Kartlar ve liste fiyatları'), h('dd', {}, link('@huggingface/tasks', 'https://www.npmjs.com/package/@huggingface/tasks'), ' paketi, ', link('Epoch AI', 'https://epoch.ai/data/machine-learning-hardware'), ' (CC BY 4.0) ve ', link('Wikipedia', 'https://en.wikipedia.org/wiki/List_of_Nvidia_graphics_processing_units'), ` (CC BY-SA 4.0)${status?.cards ? `; ${num(status.cards.count)} kart, son okuma ${moment(status.cards.readAt)}` : ''}.`),
        h('dt', {}, 'Kira'), h('dd', {}, link('GetDeploying', 'https://getdeploying.com/dataset/gpu-prices'), ' (CC BY 4.0): yüzden fazla firmanın yayımladığı, her gün yeniden okunan fiyatlar.'),
        h('dt', {}, 'Sunucu fiyatı'), h('dd', {}, 'Bunu yayımlayan bir kaynak yok; kural bizim: 8.000 $ ve kart belleğinin iki katı RAM (GB başına 50 $). 2026’da görülen sekiz tam sistem teklifinin en çok %16 uzağında kaldı.'),
        status && [h('dt', {}, 'Hangi model hangi kartta çalışır'), h('dd', {}, `vLLM’in kodundan çıkarılmış kurallar: ${status.engine.checked} sürümü, ${day(status.engine.checkedOn)}.${status.engine.latest && status.engine.latest !== status.engine.checked ? ` Şu anki sürüm ${status.engine.latest}.` : ''} Bir modelin tarifi varsa öne o geçer: `, link('vLLM Recipes', 'https://recipes.vllm.ai'), ' (Apache-2.0), vLLM ekibinin modeli hangi kartta kendisinin çalıştırdığını yazar; canlı okunur.')],
      ),
      h('h3', {}, 'Terimler'),
      h('dl', {}, TERMS.map(([k, v]) => [h('dt', {}, k), h('dd', {}, v)])),
    );
  },
};

export const TABS: readonly Tab[] = [why, growth, cards, models, own, technical];
/** A number typed into the field of an assumption; an empty field goes back to the usual one. */
export const typed = (key: OwnKey, value: string, times = 1): State['own'] => {
  const v = ownWithin(key, value.trim() === '' ? Number.NaN : Number(value) * times);
  return v === undefined ? {} : { [key]: v };
};
