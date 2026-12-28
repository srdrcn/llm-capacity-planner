import fc from 'fast-check';
import { describe, expect, it } from 'vitest';
import { START, paceOf, type State } from '../../src/page/state';
import {
  day,
  engineText,
  fast,
  gb,
  headlineOf,
  kilowatts,
  limitText,
  memoryOf,
  listedLine,
  modelLine,
  moment,
  nameOf,
  NO_USAGE,
  notesOf,
  num,
  obstacleText,
  percent,
  PROBLEM,
  PURPOSE,
  range,
  reasonsOf,
  recipeText,
  rough,
  sceneOf,
  seconds,
  startText,
  TERMS,
  tilesOf,
  usageText,
  usd,
  VERDICT,
  whyNot,
  words,
  type Tile,
} from '../../src/page/text';
import { trafficOf } from '../../src/page/traffic';
import { viewOf, type Shown, type View } from '../../src/page/view';
import { rater, type Service } from '../../src/sizing/advice';
import { usual } from '../../src/sizing/load';
import type { ModelAnswer, ModelInfo } from '../../src/web/model';
import { answerOf, cardOf, type Sample } from '../helpers/answers';

interface Said {
  state: State;
  answer: ModelAnswer;
  view: View;
  shown: Shown & { service: Service };
}

/** What the page works out for these choices. */
function said(over: Partial<State> = {}, sample: Sample = 'gpt-oss-120b', change: (a: ModelAnswer) => ModelAnswer = (a) => a): Said {
  const state: State = { ...START, ...over };
  const answer = change(answerOf(sample));
  const view = viewOf(state, answer, rater(paceOf(state)));
  return { state, answer, view, shown: view.shown as Said['shown'] };
}
const headline = (over?: Partial<State>, sample?: Sample) => {
  const s = said(over, sample);
  return headlineOf(s.state, s.view);
};
const tiles = (over?: Partial<State>, sample?: Sample, change?: (a: ModelAnswer) => ModelAnswer): Tile[] => {
  const s = said(over, sample, change);
  return tilesOf(s.state, s.view, s.shown);
};
const notes = (over?: Partial<State>, sample?: Sample, change?: (a: ModelAnswer) => ModelAnswer) => {
  const s = said(over, sample, change);
  return notesOf(s.state, s.answer, s.view, s.shown);
};
const reasons = (over?: Partial<State>, sample?: Sample, change?: (a: ModelAnswer) => ModelAnswer) => {
  const s = said(over, sample, change);
  return s.shown.service ? reasonsOf(s.state, s.view, s.answer, s.shown) : whyNot(s.state, s.view, s.answer, s.shown);
};
const model = (over: Partial<ModelInfo>) => (a: ModelAnswer): ModelAnswer => ({ ...a, model: { ...a.model, ...over } });

describe('numbers as people read them', () => {
  it('a point between thousands, a comma before decimals, and two figures for an estimate', () => {
    expect([num(1234.56), num(1234.56, 1), rough(3.14), rough(48.6), rough(1069), rough(12_345), percent(0.296), words(300)]).toEqual(['1.235', '1.234,6', '3,1', '49', '1.100', '12.000', '%30', '150']);
    expect([usd(1.234), usd(8.5), usd(26_199.7), usd(1817.7), usd(472_000)]).toEqual(['1,23 $', '8,5 $', '26.200 $', '1.820 $', '472.000 $']);
    expect([gb(7.24e9), gb(756.2e9), fast(96, 'chat'), fast(96, 'code'), kilowatts({ powerW: 600 }, 3)]).toEqual(['7,2 GB', '756 GB', '48 kelime', '96 token', '1,8 kW']);
    expect([range(330, 512), range(1000, 1020), range(0, 512)]).toEqual(['330 – 510', '1.000', 'en çok 510']);
  });

  it('times and names', () => {
    expect([0.02, 0.94, 1.26, 15.4, 89.6, 600, 9000].map(seconds)).toEqual(['0,1 sn', '0,9 sn', '1,3 sn', '15 sn', '90 sn', '10 dk', '3 saat']);
    expect([day('2026-09-18'), nameOf('Qwen/Qwen3-32B'), nameOf('gpt-oss')]).toEqual(['18 Eylül 2026', 'Qwen3-32B', 'gpt-oss']);
    expect(moment('2026-12-28T09:05:00Z')).toMatch(/^2[789] Aralık \d\d:\d5$/);
  });
});

describe('headlineOf', () => {
  it('enough, only just enough, and not enough, with the number that would do', () => {
    expect(headline()).toEqual({ title: '200 kişi için 1 adet RTX PRO 6000 yeter', verdict: 'sure', text: 'Hesap %30 iyimser çıksa bile yeter.' });
    expect(headline({ people: 3000, card: 'h200', cards: 2 })).toEqual({ title: '3.000 kişi için 2 adet H200 ucu ucuna yeter', verdict: 'likely', text: 'Hesap tutarsa yeter; sunucu hesaptan %30 yavaş çıkarsa yetmez. Rahat etmek için 4 adet gerekir.', fix: 4 });
    expect(headline({ people: 5000, card: 'h200', cards: 1 })).toMatchObject({ title: '5.000 kişi için 1 adet H200 yetmez', verdict: 'short', fix: 4 });
    expect(headline({ people: 5000, card: 'h200', cards: 1 }).text).toMatch(/^Yaklaşık [\d.]+ kişiye kadar yetişir\. 5\.000 kişi için en az 4 adet gerekir\.$/);
  });

  it('with one’s own measurement the margin is smaller', () => {
    expect(headline({ pace: 1.3 }).text).toBe('Hesap %10 iyimser çıksa bile yeter.');
  });

  it('when no number of the card is enough for certain, none is named', () => {
    const never = { own: { tokS: 280 }, card: 'b200' };
    expect(headline({ ...never, cards: 8 })).toEqual({ title: '200 kişi için 8 adet B200 ucu ucuna yeter', verdict: 'likely', text: 'Hesap tutarsa yeter; sunucu hesaptan %30 yavaş çıkarsa yetmez.' });
    const short = headline({ ...never, people: 100_000, cards: 1 });
    expect(short).not.toHaveProperty('fix');
    expect(short.text).toMatch(/^Yaklaşık [\d.]+ kişiye kadar yetişir\.$/);
  });

  it('what a sum of money buys, and what more would cost', () => {
    const buy = headline({ mode: 'budget', usd: 100_000, people: 2000 });
    expect(buy).toMatchObject({ title: '100.000 $ ile 2 adet H100', verdict: 'sure' });
    expect(buy.text).toMatch(/^En çok kişiye bakan seçenek bu: [\d.]+ – [\d.]+ kişi\. 2\.000 kişiye rahat yeter\.$/);
    const tight = headline({ mode: 'budget', usd: 100_000, people: 4000 });
    expect(tight).toMatchObject({ verdict: 'likely', fix: 4, fixUsd: 160_000 });
    expect(tight.text).toContain('4.000 kişiye ucu ucuna yeter.');
    const rent = headline({ mode: 'budget', usd: 3000, pay: 'rent', people: 20_000 });
    expect(rent.title).toMatch(/^3\.000 \$ aylık kira ile \d+ adet /);
    expect(rent.text).toContain('20.000 kişiye yetmez.');
    expect(rent.fixUsd! / (cardOf('gpt-oss-120b', rent.title.split(' adet ')[1]!).rent!.usual * 730)).toBeCloseTo(rent.fix!, 6);
    // Once a number is picked it is told like any other.
    expect(headline({ mode: 'budget', usd: 100_000, people: 2000, cards: 2, card: 'h100' }).title).toBe('2.000 kişi için 2 adet H100 yeter');
  });

  it('money that buys nothing: the least that would', () => {
    expect(headline({ mode: 'budget', usd: 500 })).toEqual({ title: 'Bu bütçe yetmiyor', verdict: 'short', text: 'En ucuz çözüm 1 adet RTX PRO 6000: yaklaşık 26.200 $.' });
    expect(headline({ mode: 'budget', usd: 500, pay: 'rent' }).text).toMatch(/^En ucuz çözüm 2 adet RTX PRO 5000: yaklaşık 1\.4[56]0 \$ \/ ay\.$/);
    // Nobody rents these out: they are named without a price.
    const s = said({ mode: 'budget', usd: 500, pay: 'rent' }, 'gpt-oss-120b', (a) => ({ ...a, cards: a.cards.map(({ rent: _, ...c }) => c) }));
    expect(headlineOf(s.state, s.view).text).toMatch(/^En ucuz çözüm \d+ adet [\w ]+\.$/);
  });

  it('cards that cannot do the work, and no card that can', () => {
    expect(headline({ card: 'l40s', cards: 1 })).toEqual({ title: '1 adet L40S bu iş için kullanılamaz', verdict: 'short', text: 'Model bu kadar karta sığmıyor: en az 2 tanesi yan yana gerekir.', fix: said({ card: 'l40s' }).shown.cards });
    expect(headline({ own: { tokS: 500 } })).toMatchObject({ title: 'Önerilen kartların hiçbiri bu işe yetmiyor', verdict: 'short' });
    expect(headline({ mode: 'budget', own: { tokS: 500 } })).toMatchObject({ title: 'Önerilen kartların hiçbiri bu işe yetmiyor' });
  });
});

describe('obstacleText', () => {
  it('says why cards cannot do the work, and what would help', () => {
    const l = { ...usual('chat', 200, true), waitS: 3 };
    const text = (o: Parameters<typeof obstacleText>[0]) => obstacleText(o, l, 'chat');
    expect(text({ why: 'engine' })).toContain('bu kart kuşağı için yazılmamış');
    expect(text({ why: 'unmeasured' })).toContain('yayımlanmış ölçüm yok');
    expect(text({ why: 'fit' })).toContain('hepsine bölünse bile sığmıyor');
    expect(text({ why: 'fit', cards: 4 })).toContain('en az 4 tanesi');
    expect(text({ why: 'size' })).toContain('(40.000 token)');
    expect(text({ why: 'memory' })).toContain('konuşmalar için yer kalmıyor');
    expect(text({ why: 'speed' })).toContain('(15 kelime/sn)');
    expect(obstacleText({ why: 'speed' }, usual('code', 20, true), 'code')).toContain('(30 token/sn)');
    expect(text({ why: 'wait' })).toContain('(3 sn)');
  });
});

describe('tilesOf', () => {
  it('chat with a model that thinks: people, speed, when the answer begins, and money', () => {
    const [reach, speed, first, money, ...more] = tiles();
    expect(more).toEqual([]);
    expect(reach).toMatchObject({ label: 'Kaç kişiye yeter', text: 'Alt sayı, sunucu hesaptan %30 yavaş çıksa bile yeter.' });
    expect(reach!.value).toMatch(/^\d+ – \d+$/);
    expect(speed!.value).toMatch(/^\d+ kelime\/sn$/);
    expect(speed!.text).toMatch(/^Okuma hızının yaklaşık [\d,]+ katı; çoğu zaman \d+\.$/);
    expect(first).toMatchObject({ label: 'Cevabın başlaması' });
    expect(first!.text).toMatch(/^Soru 0,\d sn içinde okunur; model sonra yaklaşık \d+ sn düşünür\.$/);
    expect(money).toEqual({ label: 'Satın alma', value: '26.200 $', text: '1 kart 8.600 $ (liste fiyatı), 1 sunucu kabaca 17.600 $; elektrik (en çok 0,6 kW) hariç. Kiralansa ayda 1.820 $.', prices: true });
  });

  it('one that does not think: how long until the first word', () => {
    expect(tiles({ thinks: false })[2]).toMatchObject({ label: 'İlk kelimeye kadar', text: 'Soru uzadıkça artar.' });
  });

  it('for tools that write code, a step of theirs, in tokens', () => {
    const t = tiles({ purpose: 'code', people: 50 });
    expect(t.map((x) => x.label)).toEqual(['Kaç kişiye yeter', 'Yoğun anda hız', 'Bir adımın süresi', 'Satın alma']);
    expect(t[1]!.value).toMatch(/^\d+ token\/sn$/);
  });

  it('requests that come faster than they are finished', () => {
    const over = { people: 50_000, card: 'h200', cards: 1 };
    expect(tiles(over).slice(1, 3)).toEqual([{ label: 'Yoğun anda hız', value: '—', text: 'İstekler, bitirildiklerinden hızlı geliyor: sıra hiç erimez.' }, { label: 'Cevabın başlaması', value: '—', text: 'Bekleme sürekli uzar.' }]);
    expect(tiles({ ...over, thinks: false })[2]!.label).toBe('İlk kelimeye kadar');
    expect(tiles({ ...over, purpose: 'code' })[2]!.label).toBe('Bir adımın süresi');
  });

  it('cards whose speed never holds in the bad case', () => {
    expect(tiles({ own: { tokS: 280 }, card: 'b200' })[0]).toMatchObject({ value: expect.stringMatching(/^en çok [\d.]+$/), text: 'Hesap tutarsa. Sunucu %30 yavaş çıkarsa istenen hız hiç tutmuyor.' });
  });

  it('with one’s own measurement the least number says so', () => {
    expect(tiles({ pace: 1.2 })[0]!.text).toBe('Alt sayı, kendi ölçümünüze küçük bir pay bırakır.');
  });

  it('cards one has: what they draw instead of what they cost', () => {
    expect(tiles({ mode: 'own', card: 'h100', cards: 3 })[3]).toEqual({ label: 'Elektrik', value: 'en çok 2,1 kW', text: 'Hiç durmadan tam güçte çalışsalar ayda 1.500 kWh; sunucu ve soğutma hariç.' });
  });

  it('rented by the month: from whom, and when buying pays', () => {
    const [low, usualUsd] = [cardOf('gpt-oss-120b', 'H200').rent!.low, cardOf('gpt-oss-120b', 'H200').rent!.usual];
    const rent = tiles({ pay: 'rent', card: 'h200', cards: 1 })[3]!;
    expect(rent).toMatchObject({ label: 'Aylık kira', value: usd(usualUsd * 730), prices: true });
    expect(rent.text).toMatch(new RegExp(`^Kart başına saatte ${usd(usualUsd).replace(' $', '')} \\$ \\(\\d+ firmanın ortası, en ucuzu ${usd(low).replace(' $', '')} \\$\\)\\. Satın almak \\(54\\.100 \\$\\) yaklaşık \\d+ ayda kendini öder; elektrik hariç\\.$`));
    expect(tiles({ pay: 'rent', card: 'h200', prices: { buy: {}, rent: { h200: 2 } } })[3]!.text).toContain('2 $ (sizin fiyatınız)');
    const with1 = (rent?: { low: number; usual: number; clouds: number }) => (a: ModelAnswer): ModelAnswer => ({ ...a, cards: a.cards.map(({ rent: _, ...c }) => ({ ...c, ...(rent ? { rent } : {}) })) });
    expect(tiles({ pay: 'rent', card: 'h200' }, 'gpt-oss-120b', with1({ low: 3, usual: 3, clouds: 1 }))[3]!.text).toContain('3 $ (tek firma)');
    expect(tiles({ pay: 'rent', card: 'h200', cards: 1 }, 'gpt-oss-120b', with1())[3]).toEqual({ label: 'Aylık kira', value: '—', text: 'Baktığımız firmalarda bu kartı kiralayan yok. Satın alma: 54.100 $.' });
    expect(tiles({ card: 'h200', cards: 1 }, 'gpt-oss-120b', with1())[3]!.text).not.toContain('Kiralansa');
  });

  it('prices of one’s own are said to be so, and a server one has costs nothing', () => {
    expect(tiles({ card: 'h200', cards: 1, prices: { buy: { h200: 30_000 }, rent: {} }, serverUsd: 0 })[3]).toMatchObject({ value: '30.000 $', text: expect.stringMatching(/^1 kart 30\.000 \$ \(sizin fiyatınız\), sunucu sizde; /) });
    expect(tiles({ card: 'h200', cards: 1, serverUsd: 12_000 })[3]!.text).toMatch(/^1 kart 32\.000 \$ \(liste fiyatı\), 1 sunucu 12\.000 \$; /);
  });
});

describe('notesOf', () => {
  it('cards that stay idle, that are sold in eights, and roads less travelled', () => {
    expect(notes({ mode: 'own', card: 'h100', cards: 3 })).toContain('Model 2 karta bölündüğü için 1 kart boşta kalıyor.');
    const eight = 'B200 tek tek satılmaz: 8 kartlık sunucu olarak alınır (yaklaşık 472.000 $). Kiralarsanız istediğiniz kadar kart alabilirsiniz.';
    expect(notes({ card: 'b200' })).toContain(eight);
    // Those who have them know.
    expect(notes({ mode: 'own', card: 'b200' })).not.toContain(eight);
    expect(notes({ card: 'rtx-pro-6000-ws' })[0]).toMatch(/daha az denenmiş bir yoldan\. Satın almadan önce kiralık bir kartta deneyin\.$/);
    expect(notes({ mode: 'own', card: 'rtx-pro-6000-ws' })[0]).toMatch(/Güvenmeden önce bir deneme yapın\.$/);
    expect(notes({ card: 'rtx-6000-ada' }, 'qwen3.5-9b')).toContain('RTX 6000 Ada için yayımlanmış ölçüm yok; süreler aynı kuşaktan ölçülmüş bir karttan, bellek hızı ve işlem gücü oranıyla hesaplandı.');
    expect(notes({ card: 'h200', people: 3000 }).join()).toContain('yarı boyda (FP8)');
  });

  it('what the engine says of the model comes first', () => {
    expect(notes({}, 'gpt-oss-120b', model({ listed: { version: '0.36.0', known: false } }))[0]).toBe('vLLM’in son sürümü (0.36.0) bu model türünü listelemiyor: hiç çalışmayabilir ya da çok daha yavaş çalışır. Almadan önce mutlaka deneyin.');
    const unlisted = (checked: boolean) => (a: ModelAnswer): ModelAnswer => {
      const { listed: _, ...m } = a.model;
      return { ...a, model: { ...m, compatChecked: checked } };
    };
    const unseen = 'vLLM’in bu model türünü çalıştırıp çalıştırmadığına şu an bakamadık: önce küçük bir denemeyle doğrulayın.';
    expect(notes({}, 'gpt-oss-120b', unlisted(false))).toContain(unseen);
    expect(notes({}, 'gpt-oss-120b', unlisted(true))).not.toContain(unseen);
  });

  it('what the engine’s team ran themselves needs no doubt, but may need a release that is not out yet', () => {
    const recipe = { page: 'https://recipes.vllm.ai/a/b', tried: ['H200'] };
    const listed = { version: '0.36.0', known: false };
    const first = (over: Partial<ModelInfo>) => notes({}, 'gpt-oss-120b', model({ listed, recipe, ...over }))[0];
    expect(first({})).not.toContain('listelemiyor');
    expect(first({ recipe: { ...recipe, tried: [] } })).toContain('listelemiyor');
    const wait = 'Bu model en az vLLM 0.37.0 istiyor, yayımlanan son sürüm ise 0.36.0: şimdilik vLLM’in geliştirme sürümü (nightly) gerekir. Böyle erken sürümlerde yayımlanan ölçümlerin üçte biri, bıraktığımız paydan da yavaş çıktı. Satın almadan önce kiralık bir kartta deneyin.';
    expect(first({ recipe: { ...recipe, from: '0.37.0' } })).toBe(wait);
    for (const from of ['0.36.0', '0.9.2', '0.36']) expect(first({ recipe: { ...recipe, from } }), from).not.toContain('nightly');
    expect(first({ listed: { version: '1.0', known: true }, recipe: { ...recipe, from: '1.0.1' } })).toContain('en az vLLM 1.0.1');
    const { listed: _, ...unread } = answerOf('gpt-oss-120b').model;
    expect(notes({}, 'gpt-oss-120b', (a) => ({ ...a, model: { ...unread, recipe, compatChecked: false } })).join()).not.toContain('bakamadık');
  });

  it('how conversations are kept, when not as usual', () => {
    const four = (a: ModelAnswer): ModelAnswer => ({ ...a, cards: a.cards.map((c) => ({ ...c, ways: c.ways.map((w) => ({ ...w, cache: 'nvfp4' as const })) })) });
    expect(notes({}, 'gpt-oss-120b', four)).toContain('Konuşmalar bellekte yaklaşık dörtte bir boyda (4 bit, NVFP4) tutuluyor; vLLM ekibi bu modeli böyle çalıştırıyor. Başlatma komutuna bunun ayarı eklendi.');
    expect(notes({ card: 'h200', people: 3000 })).toContain('Konuşmalar bellekte yarı boyda (FP8) tutuluyor; cevaplardaki fark çoğu işte görülmez. Başlatma komutuna bunun ayarı eklendi.');
  });

  it('smaller versions of the model, where they may save a card', () => {
    const lighter = model({ lighter: [{ id: 'a/b', format: 'nvfp4' }, { id: 'a/c', format: 'w3a8' }] });
    const said = 'Aynı modelin daha az yer kaplayan sürümü de var (4 bit (NVFP4), w3a8): daha az kart isteyebilir, cevapları biraz değişebilir. “Modeller” bölümünde yan yana duruyorlar.';
    expect(notes({ people: 1000 }, 'glm-5', lighter)).toContain(said);
    expect(notes({ people: 50_000, card: 'h200', cards: 1 }, 'gpt-oss-120b', lighter)).toContain(said);
    // One card is enough already.
    expect(notes({}, 'gpt-oss-120b', lighter)).not.toContain(said);
  });

  it('what a lower speed would save, bought or rented', () => {
    const said = (over: Partial<State>) => notes({ people: 3000, ...over }).find((n) => n.startsWith('En yoğun anda saniyede'));
    expect(said({})).toMatch(/^En yoğun anda saniyede 15 kelime yerine 10 kelime yeterse 2 kart yeter \([\d.]+ \$\)\. İstenen hızı varsayımlardan değiştirebilirsiniz\.$/);
    expect(said({ pay: 'rent', card: 'h100' })).toMatch(/kart yeter \(ayda [\d.]+ \$\)/);
    expect(said({ cards: 6 })).toBeUndefined();
  });

  it('word tables in the server’s own memory, a speed that never holds for certain, and requests cut to what the model reads', () => {
    expect(notes({}, 'gpt-oss-120b', model({ hostGB: 42.4 }))).toContain('Modelin kelime tabloları kartta değil sunucunun kendi belleğinde durur: her kopya için yaklaşık 42 GB boş RAM gerekir.');
    expect(notes({ own: { tokS: 280 }, card: 'b200' })).toContain('Bu kartla, sayısı ne olursa olsun, kötü ihtimalde istenen hız tutmuyor.');
    expect(notes({ purpose: 'code' })).toContain('Model en çok 131.072 token okuyabiliyor; daha uzun istekler kısaltıldı.');
    expect(notes()).toHaveLength(1);
  });
});

describe('the engine and its team', () => {
  it('whether it runs the model, and from which release on', () => {
    const listed = { version: '0.36.0', known: true };
    const recipe = { page: 'https://recipes.vllm.ai/a/b', tried: ['H200'], from: '0.31.0' };
    expect(engineText({ listed, recipe, compatChecked: true })).toBe('vLLM 0.36.0; kendi listesine göre bu model türünü çalıştırıyor. En az 0.31.0 sürümü gerekir.');
    const doubt = 'Bu tür çok yeni olduğu için karta özel kuralları henüz doğrulanmadı.';
    expect(engineText({ listed: { ...listed, known: false }, compatChecked: false })).toBe(`vLLM 0.36.0; kendi listesinde bu model türü yok. ${doubt}`);
    expect(engineText({ recipe: { ...recipe, tried: [] }, compatChecked: false })).toBe(`En az 0.31.0 sürümü gerekir. ${doubt}`);
    expect(engineText({ compatChecked: true })).toBe('vLLM; sürüm listesi şu an okunamıyor.');
  });

  it('where they ran it, seen from the card chosen', () => {
    const recipe = { page: 'https://recipes.vllm.ai/a/b', tried: ['H200', 'B200'], updated: '2026-12-23' };
    expect(recipeText(recipe, { name: 'H200', tried: { name: 'H200', own: true } })).toBe('Uçtan uca denedikleri: H200, B200. H200 bunlardan biri. Son güncelleme 23 Aralık 2026.');
    expect(recipeText(recipe, { name: 'H100', tried: { name: 'H200', own: false } })).toContain(' H100, H200 ile aynı kuşaktan. ');
    const { updated: _, ...undated } = recipe;
    expect(recipeText(undated, { name: 'L40S' })).toBe('Uçtan uca denedikleri: H200, B200.');
    expect(recipeText({ ...recipe, tried: [] }, { name: 'L40S' })).toBe('Modeli NVIDIA kartlarında uçtan uca denediklerini yazmıyorlar. Son güncelleme 23 Aralık 2026.');
    expect(recipeText({ ...undated, drafts: true }, { name: 'L40S' })).toMatch(/B200\. Tarifte bir de hızlandırma ayarı var \(speculative decoding\): .* Bu hesap onu saymaz; açarsanız kazancı üstüne eklenir\.$/);
  });

  it('what to know about the start command', () => {
    const last = 'Bellek payını (--gpu-memory-utilization) vLLM 0.34 ve sonrası kendisi en iyi ayarlar; vermeyin.';
    expect(startText({ hub: 'huggingface' }, {}, 1)).toBe(last);
    const all = startText({ hub: 'modelscope' }, { start: { env: [], args: ['--tool-call-parser x', '--trust-remote-code'] } }, 3);
    expect(all).toMatch(/^Bu komut bir kopya içindir\. 3 kopyanın her birini kendi kartlarında/);
    expect(all).toContain('“pip install modelscope”');
    expect(all).toContain('Sondaki ayarlar vLLM ekibinin bu model için yazdığı tariften geliyor. “--trust-remote-code” modelin yayıncısının yazdığı kodu da çalıştırır: yalnızca güvendiğiniz bir yayıncıysa kullanın.');
    expect(all.endsWith(last)).toBe(true);
    expect(startText({ hub: 'huggingface' }, { start: { env: ['A=1'], args: [] } }, 1)).toBe(last);
    expect(startText({ hub: 'huggingface' }, { start: { id: 'lab/A', env: [], args: [] } }, 1)).toBe(`vLLM ekibi bu kartta modelin aynı boydaki başka dosyalarını kullanıyor; komutta onların adı var. ${last}`);
  });
});

describe('why it is so many cards', () => {
  it('step by step, each with the numbers of this answer', () => {
    const r = reasons();
    expect(r.map((x) => x.title)).toEqual(['Önemli olan kişi sayısı değil, aynı anda yazılan cevap sayısı', 'Bellek: model bir kez, her konuşma ayrı ayrı yer kaplar', 'Hız: kart her adımda herkese birer parça yazar', 'Kaç kart', 'Neden pay bırakıyoruz']);
    expect(r[0]!.text).toMatch(/^200 kişinin her biri en yoğun saatte ortalama 2 istek gönderiyor: en yoğun anda dakikada yaklaşık 7,7 istek\. Bir cevap ortalama \d+ sn sürdüğü için aynı anda ortalama [\d,]+, en yoğun anda \d+ cevap yazılıyor\.$/);
    expect(r[1]!.text).toMatch(/^Kartın 96 GB belleğine önce model yerleşiyor\. Kalan yer aynı anda \d+ konuşma alıyor; en yoğun anda \d+ gerekiyor\./);
    expect(r[2]!.text).toMatch(/^Bir adım tek kişi varken [\d,]+ milisaniye, \d+ kişi varken [\d,]+ milisaniye sürüyor\. Bu yüzden/);
    expect(r[3]!.text).toMatch(/^Modelin tamamı bir karta sığıyor\. Bir kart rahatça [\d.]+ kişiye bakıyor\. Sınırı hız koyuyor/);
    expect(r[4]!.text).toContain('(vLLM 0.24.0, 18 Eylül 2026)');
    expect(reasons({ pace: 1.25 })[4]).toEqual({ title: 'Kendi ölçümünüz', text: 'Bir adımın süresi, kendi kartınızda ölçtüğünüz gibi hesabın 1,25 katı alındı. Bu yüzden yalnızca %10 pay bırakılıyor.' });
  });

  it('copies of a model on one card, on several, and over several servers', () => {
    expect(reasons({ card: 'rtx-pro-6000-ws', cards: 3 })[3]!.text).toMatch(/^Modelin tamamı bir karta sığıyor; her kart kendi kopyasını çalıştırıyor\. Bir kopya rahatça [\d.]+ kişiye bakıyor; 3 kopya, 3 kart ediyor\. /);
    expect(reasons({ card: 'l40s', cards: 2 })[3]!.text).toMatch(/^Model 2 karta bölünüyor; kartlar her kelimeyi birlikte hesaplıyor\. Bu 2 kart rahatça [\d.]+ kişiye bakıyor\. /);
    expect(reasons({ people: 1000 }, 'glm-5')[3]!.text).toMatch(/^Bir kopya 8 karta bölünüyor; kartlar her kelimeyi birlikte hesaplıyor\. Bir kopya rahatça [\d.]+ kişiye bakıyor; 2 kopya, 16 kart ediyor \(2 sunucu\)\. /);
    expect(reasons({ own: { tokS: 280 }, card: 'b200', cards: 1 })[3]!.text).toMatch(/Bir kart hesap tutarsa [\d.]+ kişiye bakıyor\. /);
  });

  it('a queue that only grows', () => {
    const r = reasons({ people: 50_000, card: 'h200', cards: 1 });
    expect(r[0]!.text).toMatch(/Bu kadar isteği kartlar bitiremiyor: her dakika sıraya yenileri ekleniyor\.$/);
    expect(r[1]!.text).not.toContain('gerekiyor');
    expect(r[2]!.text).toMatch(/^Bir adım tek kişi varken [\d,]+ milisaniye sürüyor\. Tek kişiye saniyede \d+ kelime yazar, ama bu kadar isteğe yetişemez/);
  });

  it('time that goes to reading is told when it is much of it', () => {
    expect(reasons({ purpose: 'code', people: 50 })[2]!.text).toMatch(/zamanının yaklaşık %\d\d kadarını da araya giren yeni istekleri okumaya harcıyor/);
    expect(reasons()[2]!.text).not.toContain('okumaya harcıyor');
    // Alone on the card, nobody shares it.
    expect(reasons({ people: 1 })[2]!.text).toMatch(/^Bir adım tek kişi varken [\d,]+ milisaniye sürüyor\. Bu yüzden/);
  });

  it('the memory of a card adds up to all of it', () => {
    for (const over of [{}, { people: 50_000, card: 'h200', cards: 1 }]) {
      const { shown } = said(over);
      const memory = memoryOf(shown.card, shown.service);
      expect(memory.map((m) => m.label)).toEqual(['Model', 'Çalışma alanı', 'Yoğun andaki konuşmalar', 'Boş yer']);
      expect(memory.reduce((sum, m) => sum + m.bytes, 0)).toBeCloseTo(shown.card.memory, -3);
      expect(Math.min(...memory.map((m) => m.bytes))).toBeGreaterThanOrEqual(0);
    }
    // When the queue only grows, all of the room is taken.
    const { shown } = said({ people: 50_000, card: 'h200', cards: 1 });
    expect(memoryOf(shown.card, shown.service)[3]!.bytes).toBe(0);
  });

  it('a model that does not fit: by how much, and whether more cards would help', () => {
    const [no, ...rest] = reasons({ card: 'h100', cards: 4 }, 'glm-5');
    expect(rest).toEqual([]);
    expect(no).toMatchObject({ title: 'Model belleğe sığmıyor', text: 'Çalışması için modelin tamamı kartların belleğinde durmalı: yaklaşık 756 GB. Bir sunucuya takılabilen 8 adet H100 673 GB veriyor.' });
    expect(no!.memory!.map((m) => m.kind)).toEqual(['model', 'missing']);
    const some = reasons({ card: 'l40s', cards: 1 });
    expect(some[0]!.text).toMatch(/Seçtiğiniz 1 adet L40S \d+ GB veriyor\.$/);
    expect(some[1]!.text).toMatch(/^Model 1, 2, 4 ya da 8 karta eşit bölünür\. Bu kartta en az 2 parça gerekiyor;/);
    expect(reasons({ card: 'l40s' }, 'glm-5')).toEqual([{ title: 'Bu kart neden olmuyor', text: obstacleText({ why: 'engine' }, usual('chat', 200, true), 'chat') }]);
  });

  it('what keeps cards from serving more people', () => {
    const l = { ...usual('chat', 200, true), waitS: 3 };
    expect((['size', 'memory', 'speed', 'wait'] as const).map((x) => limitText(x, l, 12, 'chat'))).toEqual([
      'Sınırı bellek koyuyor: en uzun istek ancak sığıyor.',
      'Sınırı bellek koyuyor: bir kopyada aynı anda en çok 12 konuşmaya yer var.',
      'Sınırı hız koyuyor: daha fazla kişide herkesin hızı istenen en düşük hızın (15 kelime/sn) altına iner.',
      'Sınırı bekleme koyuyor: daha fazla kişide ilk kelime 3 sn sınırını aşar.',
    ]);
  });
});

describe('sceneOf', () => {
  const { shown } = said();
  const both = said({ people: 1000 }, 'glm-5').shown;
  const t = { each: 1, speed: 1, drowning: false, copies: 1, runs: [{}] } as unknown as Parameters<typeof sceneOf>[0];

  it('the moving picture in words', () => {
    expect(sceneOf(t, shown)).toEqual({ title: 'En yoğun dakikalar böyle geçer', text: 'Hesabın canlandırması, gerçek hızında. Soldaki her şekil bir kişi; yeşiller cevap alıyor. Her istek yer varsa karta gider, yoksa sırada bekler. Karttaki kutular yazılan cevaplardır; doldukça biterler.' });
    expect(sceneOf({ ...t, each: 38, speed: 5, copies: 9 }, shown).text).toMatch(/5 kat hızlandırılmış\. Soldaki her nokta yaklaşık 38 kişi; .* 9 karttan 1 tanesi gösteriliyor\.$/);
    expect(sceneOf({ ...t, copies: 9 }, both).text).toMatch(/Bir kopya için 8 kart birlikte çalışıyor\. 9 kopyadan 1 tanesi gösteriliyor\.$/);
    expect(sceneOf({ ...t, drowning: true }, shown)).toMatchObject({ title: 'En yoğun dakikalarda sıra böyle büyür', text: expect.stringMatching(/sıra hiç erimiyor\.$/) });
  });
});

describe('listedLine', () => {
  it('says how large a proposed model is, why it is listed, and when to look at its licence', () => {
    const m = { paramsB: 35, popularity: 1_266_051, createdAt: '2026-12-03T02:27:32Z', license: 'apache-2.0' };
    expect(listedLine(m, 'downloaded')).toBe('Dengeli, çoğu işe yeter · ayda 1,3 milyon indirme');
    expect(listedLine(m, 'newest')).toBe('Dengeli, çoğu işe yeter · 3 Aralık 2026');
    expect(listedLine({ ...m, paramsB: 9, popularity: 363_131, license: 'mit' }, 'downloaded')).toBe('Küçük ve hızlı · ayda 360 bin indirme');
    expect(listedLine({ ...m, paramsB: 754, license: 'other' }, 'newest')).toBe('Büyük, zor işler için · 3 Aralık 2026 · lisansına bakın');
    expect(listedLine({ ...m, unreadable: true }, 'newest')).toBe('Dengeli, çoğu işe yeter · 3 Aralık 2026 · bu sayfa henüz hesaplayamıyor');
  });
});

describe('modelLine and usageText', () => {
  it('a model in a line', () => {
    const { model: m } = answerOf('gpt-oss-120b');
    expect(modelLine(m)).toBe('120 milyar parametre · 4 bit (MXFP4) · cevaptan önce düşünür');
    expect(modelLine({ ...m, paramsB: 2811.4, format: 'q3', thinks: false, vision: true })).toBe('2,81 trilyon parametre · q3 · görsel de okur');
  });

  it('what was found in a record', () => {
    const u = { requests: 12_400, own: {} };
    expect(usageText(u)).toBe('12.400 istek okundu. Zamanları bulunamadığı için kişi başı istek sayısı çıkarılamıyor.');
    expect(usageText({ ...u, hours: 5.5, busiest: 310 })).toBe('12.400 istek okundu, 5,5 saat; en yoğun saatte 310 istek gelmiş.');
    expect(usageText({ ...u, hours: 720, busiest: 310 })).toContain(', 30 gün; ');
  });
});

/** Every text of a thing, however deep. */
const texts = (x: unknown): string[] => (typeof x === 'string' ? [x] : x && typeof x === 'object' ? Object.values(x).flatMap(texts) : []);
/** Signs of a number that was not one, of something missing, or of a sentence that lost a part. */
const BROKEN = /NaN|undefined|null|Infinity|∞|\[object|\$\{| {2}| [.,;]|\.\.|\(\)/;

describe('no text is ever broken', () => {
  it('fixed ones', () => {
    for (const t of texts([PROBLEM, PURPOSE, VERDICT, NO_USAGE, TERMS])) expect(t).not.toMatch(BROKEN);
  });

  it.each<Sample>(['gpt-oss-120b', 'qwen3.5-9b', 'glm-5'])('whatever is chosen for %s', (sample) => {
    // Four cards of each sample: one with a link, one without, one that is too small, and one never proposed.
    const few = (a: ModelAnswer): ModelAnswer => ({ ...a, cards: a.cards.filter((c) => ['B200', 'H100', 'L40S', 'RTX 3090'].includes(c.name)) });
    const state = fc.record({
      purpose: fc.constantFrom('chat' as const, 'documents' as const, 'code' as const),
      people: fc.constantFrom(1, 3, 40, 700, 12_000, 1_000_000),
      mode: fc.constantFrom('advise' as const, 'own' as const, 'budget' as const),
      pay: fc.constantFrom('buy' as const, 'rent' as const),
      usd: fc.constantFrom(1000, 50_000, 5_000_000),
      card: fc.constantFrom(undefined, 'h100', 'l40s', 'rtx-3090', 'b200'),
      cards: fc.constantFrom(undefined, 1, 3, 8, 200),
      own: fc.record({ tokS: fc.constantFrom(1, 20, 250), longest: fc.constantFrom(1000, 40_000, 1_000_000), answer: fc.constantFrom(2, 600, 50_000) }, { requiredKeys: [] }),
      pace: fc.constantFrom(undefined, 0.4, 2),
      thinks: fc.constantFrom(undefined, true, false),
      serverUsd: fc.constantFrom(undefined, 0, 9000),
    });
    const defined = (o: object) => Object.fromEntries(Object.entries(o).filter(([, v]) => v !== undefined)) as Partial<State>;
    fc.assert(
      fc.property(state, (over) => {
        const s = said(defined(over), sample, few);
        const out: unknown[] = [headlineOf(s.state, s.view)];
        if (s.shown) {
          out.push(notesOf(s.state, s.answer, s.view, s.shown));
          if (s.shown.service) out.push(tilesOf(s.state, s.view, s.shown), reasonsOf(s.state, s.view, s.answer, s.shown), sceneOf(trafficOf(s.shown.service, s.view.load, { copies: 6, figures: 80 }), s.shown));
          else out.push(whyNot(s.state, s.view, s.answer, s.shown));
        }
        for (const t of texts(out)) expect(t).not.toMatch(BROKEN);
      }),
      { numRuns: 20 },
    );
  });
});
