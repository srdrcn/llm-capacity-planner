/**
 * What the page says, in plain Turkish: numbers written as people read them, and a sentence for every outcome. Sentences
 * are built so that no ending has to follow a name or a number.
 */
import type { CacheFormat } from '../model/vllm-kv';
import type { Order, Proposed, Rule } from '../web/discover';
import { arrivalRate, type Load, type Purpose } from '../sizing/load';
import { SLOWER, type Limit, type Verdict } from '../sizing/size';
import { stepUs } from '../sizing/step';
import { costOf, partsOf, type Service } from '../sizing/advice';
import type { CardAnswer, ModelAnswer, ModelInfo, Problem } from '../web/model';
import { MONTH, monthsToEven, type Obstacle, type Shown, type View } from './view';
import { cardKey, type State } from './state';
import type { Traffic } from './traffic';
import type { NoUsage, Usage } from './usage';

export const num = (x: number, digits = 0): string => x.toLocaleString('tr-TR', { maximumFractionDigits: digits });
/** An estimate is good for two figures: 1.069 is said as 1.100. */
export const rough = (x: number): string => num(x < 100 ? x : Number(x.toPrecision(2)), x < 10 ? 1 : 0);
export const usd = (x: number): string => `${num(x < 10_000 ? Number(x.toPrecision(3)) : Number(x.toPrecision(4)), x < 10 ? 2 : 0)} $`;
/** "35 milyar", "2,8 trilyon": the size of a model. */
export const parameters = (billions: number): string => (billions >= 1000 ? `${num(billions / 1000, 2)} trilyon` : `${rough(billions)} milyar`);
export const gb = (bytes: number): string => `${num(bytes / 1e9, bytes < 1e10 ? 1 : 0)} GB`;
export const percent = (share: number): string => `%${num(share * 100)}`;

/** A token is about half a Turkish word; people read about three and a half words a second. */
export const WORDS = 0.5;
const READING = 3.5;
export const words = (tokens: number): string => rough(tokens * WORDS);

/** What speed is told in: words, as they are read; tokens for those whose tools write code. */
export const UNIT: Record<Purpose, { name: string; each: number }> = { chat: { name: 'kelime', each: WORDS }, documents: { name: 'kelime', each: WORDS }, code: { name: 'token', each: 1 } };
/** "54 kelime", for tokens a second. */
export const fast = (tokS: number, purpose: Purpose): string => `${rough(tokS * UNIT[purpose].each)} ${UNIT[purpose].name}`;

export function seconds(s: number): string {
  if (s < 0.95) return `${num(Math.max(0.1, s), 1)} sn`;
  if (s < 90) return `${num(s, s < 10 ? 1 : 0)} sn`;
  return s < 90 * 60 ? `${num(s / 60)} dk` : `${num(s / 3600)} saat`;
}

export const day = (iso: string): string => new Date(iso).toLocaleDateString('tr-TR', { day: 'numeric', month: 'long', year: 'numeric', timeZone: 'UTC' });
export const moment = (iso: string): string => new Date(iso).toLocaleString('tr-TR', { day: 'numeric', month: 'long', hour: '2-digit', minute: '2-digit' });

/** "Qwen3-32B" of "Qwen/Qwen3-32B". */
export const nameOf = (id: string): string => id.slice(id.indexOf('/') + 1);

export const PURPOSE: Record<Purpose, { title: string; text: string }> = {
  chat: { title: 'Sohbet', text: 'Soru sorma, yazı yazdırma' },
  documents: { title: 'Belge', text: 'Uzun belgeleri okuma, özetleme' },
  code: { title: 'Kod', text: 'Kod yazan araçlar, ajanlar' },
};

/** The two orders the proposed models are listed in. */
export const ORDER: Record<Order, string> = { downloaded: 'En çok indirilen', newest: 'En yeni' };

/** Licences that allow commercial use without conditions on who uses it. */
const OPEN = new Set(['apache-2.0', 'mit']);

/** Why a listed model is not proposed, for the page to say: nothing is left out without a word. */
export const LEFT_OUT: Record<Rule, string> = {
  replaced: 'Aynı modelin daha yeni sürümü çıkmış',
  untried: 'vLLM ekibi denememiş',
  copy: 'Başkasının modelinden yapılmış kopya ya da sürüm',
  old: 'Bir yıldan eski',
  small: '6 milyar parametreden küçük',
  other: 'Sohbet için değil, güvenlik eğitimi silinmiş ya da boyu yazmıyor',
};

/** What a proposed model is, for someone who knows none: its size, what put it in the list, and a licence to look at. */
export function listedLine(m: Pick<Proposed, 'paramsB' | 'popularity' | 'createdAt' | 'license' | 'unreadable'>, order: Order): string {
  const b = m.paramsB as number;
  const size = b < 20 ? 'Küçük ve hızlı' : b < 100 ? 'Dengeli, çoğu işe yeter' : 'Büyük, zor işler için';
  const many = m.popularity >= 1e6 ? `${num(m.popularity / 1e6, 1)} milyon` : `${rough(m.popularity / 1000)} bin`;
  return [size, order === 'newest' ? day(m.createdAt) : `ayda ${many} indirme`, !OPEN.has(m.license) && 'lisansına bakın', m.unreadable && 'bu sayfa henüz hesaplayamıyor'].filter(Boolean).join(' · ');
}

export const FORMAT: Record<string, string> = {
  bf16: 'tam boy (BF16)',
  fp8: '8 bit (FP8)',
  mxfp8: '8 bit (MXFP8)',
  int8: '8 bit (INT8)',
  int4: '4 bit (INT4)',
  nvfp4: '4 bit (NVFP4)',
  mxfp4: '4 bit (MXFP4)',
  fp4: '4 bit (FP4)',
};

export const PROBLEM: Record<Problem | 'offline' | 'server', { title: string; text: string }> = {
  offline: { title: 'Sunucuya ulaşılamıyor', text: 'İnternet bağlantınızı kontrol edip yeniden deneyin.' },
  server: { title: 'Beklenmeyen bir hata oldu', text: 'Birazdan yeniden deneyin.' },
  unreachable: { title: 'Veri kaynağına şu an ulaşılamıyor', text: 'Bilgiler her seferinde canlı okunur; eski bir bilgi göstermiyoruz. Birkaç dakika sonra yeniden deneyin.' },
  'not-found': { title: 'Bu model bulunamadı', text: 'Adını kontrol edin ya da aramadan seçin.' },
  gated: { title: 'Bu model izin istiyor', text: 'Yayıncısı, lisansı onaylamayanlara dosyalarını açmıyor. Başka bir model seçin.' },
  unreadable: { title: 'Bu model okunamadı', text: 'Dosyaları desteklenen biçimde değil. Başka bir sürümünü deneyin.' },
  unsized: { title: 'Bu modelin hızı hesaplanamıyor', text: 'Ayar dosyası, bir kelimenin modelin ne kadarından geçtiğini söylemiyor. Tahmin yürütmek yerine sonuç göstermiyoruz.' },
  'bad-request': { title: 'Bu bir model adına benzemiyor', text: 'Ad “yayıncı/model” biçimindedir; örneğin Qwen/Qwen3-32B.' },
};

export const NO_USAGE: Record<NoUsage, string> = {
  unknown: 'Bu dosyada istek ve cevap uzunluğu bulunamadı. Her satırda “prompt_tokens / input_tokens” ve “completion_tokens / output_tokens” gibi iki sütun olmalı.',
  summed: 'Bu dosyanın satırları tek tek istekler değil, toplamlar; kaç isteğin toplamı oldukları da yazmıyor. Her isteği ayrı satırda gösteren ya da istek sayısını da (“requests” gibi bir sütunda) veren bir döküm seçin.',
};

/** What was found in a record: "12.400 istek okundu, 30 gün; en yoğun saatte 310 istek gelmiş." */
export function usageText(u: Usage): string {
  const time = u.hours === undefined ? '' : `, ${u.hours < 48 ? `${num(u.hours, 1)} saat` : `${num(u.hours / 24)} gün`}`;
  return `${num(u.requests)} istek okundu${time}${u.busiest === undefined ? '. Zamanları bulunamadığı için kişi başı istek sayısı çıkarılamıyor' : `; en yoğun saatte ${num(u.busiest)} istek gelmiş`}.`;
}

export const VERDICT: Record<Verdict, { icon: string; title: string }> = {
  sure: { icon: '✓', title: 'Rahat' },
  likely: { icon: '!', title: 'Sınırda' },
  short: { icon: '✕', title: 'Yetmez' },
};

const pieces = (cards: number, name: string) => `${num(cards)} adet ${name}`;

/** Why a number of cards cannot do the work at all, and what would help. */
export function obstacleText(o: Obstacle, l: Load, purpose: Purpose): string {
  switch (o.why) {
    case 'engine':
      return 'vLLM bu modeli bu kartta çalıştıramıyor: gereken hesap yöntemi bu kart kuşağı için yazılmamış.';
    case 'unmeasured':
      return 'Bu kart kuşağı için yayımlanmış ölçüm yok; hızını tahmin etmiyoruz.';
    case 'fit':
      return o.cards ? `Model bu kadar karta sığmıyor: en az ${num(o.cards)} tanesi yan yana gerekir.` : 'Model, bir sunucudaki kartların hepsine bölünse bile sığmıyor.';
    case 'size':
      return `Model sığıyor, ama izin verilen en uzun istek (${num(l.longest)} token) kalan belleğe sığmıyor. Varsayımlardan en uzun isteği kısaltın ya da belleği daha büyük bir kart seçin.`;
    case 'memory':
      return 'Model sığıyor, ama konuşmalar için yer kalmıyor. Belleği daha büyük bir kart seçin.';
    case 'speed':
      return `Tek kişi kullansa bile istenen en düşük hıza (${fast(l.tokS, purpose)}/sn) ulaşılamıyor. Daha hızlı bir kart ya da daha küçük bir model seçin.`;
    case 'wait':
      return `İlk kelime, istenen süre içinde (${seconds(l.waitS)}) gelmiyor. Daha hızlı bir kart seçin.`;
  }
}

export interface Headline {
  title: string;
  verdict?: Verdict;
  text: string;
  /** The number of cards that would be enough, when the one shown is not (for certain), and what they cost when money is the question. */
  fix?: number;
  fixUsd?: number;
}

export function headlineOf(s: State, v: View): Headline {
  const { shown, load } = v;
  if (!shown) {
    const cheapest = v.options[0];
    const enough = cheapest && (cheapest.sure ?? cheapest.likely);
    if (s.mode === 'budget' && cheapest && enough)
      return { title: 'Bu bütçe yetmiyor', verdict: 'short', text: `En ucuz çözüm ${pieces(enough.cards, cheapest.card.name)}${cheapest.usd === undefined ? '' : `: yaklaşık ${usd(s.pay === 'rent' ? cheapest.usd * MONTH : cheapest.usd)}${s.pay === 'rent' ? ' / ay' : ''}`}.` };
    return { title: 'Önerilen kartların hiçbiri bu işe yetmiyor', verdict: 'short', text: 'Daha küçük bir model seçin ya da varsayımlardan en düşük hızı veya en uzun isteği azaltın.' };
  }
  const { card, cards, service, obstacle, option } = shown;
  const what = pieces(cards, card.name);
  const enough = option.sure?.cards;
  const fixUsd = enough === undefined || s.mode !== 'budget' ? undefined : costOf(card, enough * (s.pay === 'rent' ? MONTH : 1), s.pay);
  const fix = enough !== undefined && enough > cards ? { fix: enough, ...(fixUsd === undefined ? {} : { fixUsd }) } : {};
  if (!service) return { title: `${what} bu iş için kullanılamaz`, verdict: 'short', text: obstacleText(obstacle as Obstacle, load, s.purpose), ...fix };
  const { verdict, fleet } = service;
  if (s.mode === 'budget' && s.cards === undefined && s.card === undefined)
    return { title: `${usd(s.usd)}${s.pay === 'rent' ? ' aylık kira' : ''} ile ${what}`, verdict, text: `En çok kişiye bakan seçenek bu: ${range(fleet.sure, fleet.likely)} kişi. ${ENOUGH[verdict](load.people)}`, ...fix };
  const title = { sure: `${num(load.people)} kişi için ${what} yeter`, likely: `${num(load.people)} kişi için ${what} ucu ucuna yeter`, short: `${num(load.people)} kişi için ${what} yetmez` }[verdict];
  const text = {
    sure: `Hesap ${percent(v.slower - 1)} iyimser çıksa bile yeter.`,
    likely: `Hesap tutarsa yeter; sunucu hesaptan ${percent(v.slower - 1)} yavaş çıkarsa yetmez.${enough === undefined ? '' : ` Rahat etmek için ${num(enough)} adet gerekir.`}`,
    short: `Yaklaşık ${rough(fleet.likely)} kişiye kadar yetişir.${enough === undefined ? '' : ` ${num(load.people)} kişi için en az ${num(enough)} adet gerekir.`}`,
  }[verdict];
  return { title, verdict, text, ...fix };
}

const ENOUGH: Record<Verdict, (people: number) => string> = {
  sure: (p) => `${num(p)} kişiye rahat yeter.`,
  likely: (p) => `${num(p)} kişiye ucu ucuna yeter.`,
  short: (p) => `${num(p)} kişiye yetmez.`,
};

/** "330 – 510"; one number when both say the same, and only the most when the least is nobody. */
export function range(least: number, most: number): string {
  if (least < 1) return `en çok ${rough(most)}`;
  const [a, b] = [rough(least), rough(most)];
  return a === b ? a : `${a} – ${b}`;
}

export interface Tile {
  label: string;
  value: string;
  text: string;
  /** It rests on prices the visitor may know better. */
  prices?: true;
}

const NEVER = 'İstekler, bitirildiklerinden hızlı geliyor: sıra hiç erimez.';

export function tilesOf(s: State, v: View, shown: Shown & { service: Service }): Tile[] {
  const { load } = v;
  const { fleet, usual } = shown.service;
  const agent = s.purpose === 'code';
  const slower = percent(v.slower - 1);
  const reach: Tile = {
    label: 'Kaç kişiye yeter',
    value: range(fleet.sure, fleet.likely),
    text: fleet.sure < 1 ? `Hesap tutarsa. Sunucu ${slower} yavaş çıkarsa istenen hız hiç tutmuyor.` : s.pace ? 'Alt sayı, kendi ölçümünüze küçük bir pay bırakır.' : `Alt sayı, sunucu hesaptan ${slower} yavaş çıksa bile yeter.`,
  };
  const last = s.mode === 'own' ? powerTile(shown) : costTile(s, shown);
  const speed = 'Yoğun anda hız';
  if (!usual.settles) return [reach, { label: speed, value: '—', text: NEVER }, { label: agent ? 'Bir adımın süresi' : load.thinking > 0 ? 'Cevabın başlaması' : 'İlk kelimeye kadar', value: '—', text: 'Bekleme sürekli uzar.' }, last];
  const often = `çoğu zaman ${rough(usual.usualTokS * UNIT[s.purpose].each)}`;
  const value = `${fast(usual.tokS, s.purpose)}/sn`;
  if (agent)
    return [
      reach,
      { label: speed, value, text: `Her geliştiricinin aracı için; ${often}.` },
      { label: 'Bir adımın süresi', value: seconds(usual.firstS + load.answer / usual.tokS), text: `Araç bir iş için modele onlarca kez sorar; her soru en yoğun anda ortalama bu kadar sürer. İlk ${seconds(usual.firstS)} okumaya gider.` },
      last,
    ];
  const thinking = load.thinking / usual.tokS;
  return [
    reach,
    { label: speed, value, text: `Okuma hızının yaklaşık ${rough((usual.tokS * WORDS) / READING)} katı; ${often}.` },
    thinking > 1
      ? { label: 'Cevabın başlaması', value: seconds(usual.firstS + thinking), text: `Soru ${seconds(usual.firstS)} içinde okunur; model sonra yaklaşık ${seconds(thinking)} düşünür.` }
      : { label: 'İlk kelimeye kadar', value: seconds(usual.firstS), text: 'Soru uzadıkça artar.' },
    last,
  ];
}

/** Kilowatts of the cards at full load. */
export const kilowatts = (card: Pick<CardAnswer, 'powerW'>, cards: number): string => `${num((card.powerW * cards) / 1000, 1)} kW`;

/** For those who have the cards already: what they draw. */
const powerTile = ({ card, cards }: Shown): Tile => ({ label: 'Elektrik', value: `en çok ${kilowatts(card, cards)}`, text: `Hiç durmadan tam güçte çalışsalar ayda ${rough((card.powerW * cards * MONTH) / 1000)} kWh; sunucu ve soğutma hariç.` });

function costTile(s: State, shown: Shown): Tile {
  const { buyUsd, rentUsd, card, cards, purchase } = shown;
  const own = s.prices[s.pay][cardKey(card.id)] !== undefined;
  if (s.pay === 'rent') {
    if (rentUsd === undefined || !card.rent) return { label: 'Aylık kira', value: '—', text: `Baktığımız firmalarda bu kartı kiralayan yok. Satın alma: ${usd(buyUsd)}.` };
    const { usual, low, clouds } = card.rent;
    const from = own ? 'sizin fiyatınız' : clouds > 1 ? `${num(clouds)} firmanın ortası, en ucuzu ${usd(low)}` : 'tek firma';
    return { label: 'Aylık kira', value: usd(rentUsd), text: `Kart başına saatte ${usd(usual)} (${from}). Satın almak (${usd(buyUsd)}) yaklaşık ${num(monthsToEven({ buyUsd, rentUsd }) as number)} ayda kendini öder; elektrik hariç.`, prices: true };
  }
  const { serversUsd, servers } = purchase;
  const parts = [`${num(purchase.cards)} kart ${usd(purchase.cardsUsd)} (${own ? 'sizin fiyatınız' : 'liste fiyatı'})`, serversUsd > 0 ? `${num(servers)} sunucu ${s.serverUsd === undefined ? 'kabaca ' : ''}${usd(serversUsd)}` : 'sunucu sizde'];
  return { label: 'Satın alma', value: usd(buyUsd), text: `${parts.join(', ')}; elektrik (en çok ${kilowatts(card, cards)}) hariç.${rentUsd === undefined ? '' : ` Kiralansa ayda ${usd(rentUsd)}.`}`, prices: true };
}

/** What keeps the cards from serving more people. */
export function limitText(limit: Limit, l: Load, hold: number, purpose: Purpose): string {
  return {
    size: 'Sınırı bellek koyuyor: en uzun istek ancak sığıyor.',
    memory: `Sınırı bellek koyuyor: bir kopyada aynı anda en çok ${num(hold)} konuşmaya yer var.`,
    speed: `Sınırı hız koyuyor: daha fazla kişide herkesin hızı istenen en düşük hızın (${fast(l.tokS, purpose)}/sn) altına iner.`,
    wait: `Sınırı bekleme koyuyor: daha fazla kişide ilk kelime ${seconds(l.waitS)} sınırını aşar.`,
  }[limit];
}

/** Conversations stored in fewer bytes than usual. */
const STORED: Partial<Record<CacheFormat, string>> = {
  fp8: 'Konuşmalar bellekte yarı boyda (FP8) tutuluyor; cevaplardaki fark çoğu işte görülmez.',
  nvfp4: 'Konuşmalar bellekte yaklaşık dörtte bir boyda (4 bit, NVFP4) tutuluyor; vLLM ekibi bu modeli böyle çalıştırıyor.',
};

/** Whether a release came after another. */
function newer(a: string, b: string): boolean {
  const [x, y] = [a, b].map((v) => v.split('.').map(Number)) as [number[], number[]];
  const i = x.findIndex((n, at) => n !== (y[at] ?? 0));
  return i >= 0 && (x[i] as number) > (y[i] ?? 0);
}

/** Things to know before buying; the most important first. */
export function notesOf(s: State, a: ModelAnswer, v: View, shown: Shown): string[] {
  const { card, cards, service, option } = shown;
  const notes: string[] = [];
  if (service && service.fleet.cards < cards) notes.push(`Model ${num(service.fleet.way.tp)} karta bölündüğü için ${num(cards - service.fleet.cards)} kart boşta kalıyor.`);
  if (card.soldIn > 1 && s.mode !== 'own') notes.push(`${card.name} tek tek satılmaz: ${num(card.soldIn)} kartlık sunucu olarak alınır (yaklaşık ${usd(costOf(card, card.soldIn, 'buy') as number)}). Kiralarsanız istediğiniz kadar kart alabilirsiniz.`);
  const tryFirst = s.mode === 'own' ? 'Güvenmeden önce bir deneme yapın.' : 'Satın almadan önce kiralık bir kartta deneyin.';
  if (service && card.partial) notes.push(`vLLM bu modeli bu kartta çalıştırıyor, ama daha az denenmiş bir yoldan. ${tryFirst}`);
  if (service && card.measured && !card.measured.own) notes.push(`${card.name} için yayımlanmış ölçüm yok; süreler aynı kuşaktan ölçülmüş bir karttan, bellek hızı ve işlem gücü oranıyla hesaplandı.`);
  const stored = service && STORED[service.fleet.way.cache];
  if (stored) notes.push(`${stored} Başlatma komutuna bunun ayarı eklendi.`);
  if (a.model.hostGB > 1) notes.push(`Modelin kelime tabloları kartta değil sunucunun kendi belleğinde durur: her kopya için yaklaşık ${num(a.model.hostGB)} GB boş RAM gerekir.`);
  const { listed, compatChecked, recipe } = a.model;
  if (listed && recipe?.from && newer(recipe.from, listed.version)) notes.unshift(`Bu model en az vLLM ${recipe.from} istiyor, yayımlanan son sürüm ise ${listed.version}: şimdilik vLLM’in geliştirme sürümü (nightly) gerekir. Böyle erken sürümlerde yayımlanan ölçümlerin üçte biri, bıraktığımız paydan da yavaş çıktı. ${tryFirst}`);
  else if (listed?.known === false && !recipe?.tried.length) notes.unshift(`vLLM’in son sürümü (${listed.version}) bu model türünü listelemiyor: hiç çalışmayabilir ya da çok daha yavaş çalışır. Almadan önce mutlaka deneyin.`);
  else if (!listed && !compatChecked && !recipe) notes.push('vLLM’in bu model türünü çalıştırıp çalıştırmadığına şu an bakamadık: önce küçük bir denemeyle doğrulayın.');
  if (service && option.sure === undefined && service.verdict !== 'sure') notes.push('Bu kartla, sayısı ne olursa olsun, kötü ihtimalde istenen hız tutmuyor.');
  if (a.model.lighter && (cards > 1 || service?.verdict !== 'sure')) notes.push(`Aynı modelin daha az yer kaplayan sürümü de var (${a.model.lighter.map((l) => FORMAT[l.format] ?? l.format).join(', ')}): daha az kart isteyebilir, cevapları biraz değişebilir. “Modeller” bölümünde yan yana duruyorlar.`);
  if (shown.slowly) {
    const { tokS, cards: fewer, buyUsd, rentUsd } = shown.slowly;
    notes.push(`En yoğun anda saniyede ${fast(v.load.tokS, s.purpose)} yerine ${fast(tokS, s.purpose)} yeterse ${num(fewer)} kart yeter (${s.pay === 'rent' && rentUsd !== undefined ? `ayda ${usd(rentUsd)}` : usd(buyUsd)}). İstenen hızı varsayımlardan değiştirebilirsiniz.`);
  }
  if (v.load.longest === a.model.maxTokens) notes.push(`Model en çok ${num(a.model.maxTokens)} token okuyabiliyor; daha uzun istekler kısaltıldı.`);
  return notes;
}

export interface Reason {
  title: string;
  text: string;
  /** The memory of one card, drawn as a bar under the text. */
  memory?: { label: string; bytes: number; kind: 'model' | 'work' | 'talk' | 'free' | 'missing' }[];
}

/** What one card of the fleet holds: the model, what the engine keeps, the conversations of the busiest moments, and what is left. */
export function memoryOf(card: CardAnswer, service: Service): NonNullable<Reason['memory']> {
  const way = partsOf(card, service.fleet);
  const { usual } = service;
  const used = usual.settles ? Math.min(1, usual.most / Math.max(1, usual.hold)) : 1;
  const room = Math.max(0, card.memory - way.weights - way.kept);
  return [
    { label: 'Model', bytes: way.weights, kind: 'model' },
    { label: 'Çalışma alanı', bytes: way.kept, kind: 'work' },
    { label: 'Yoğun andaki konuşmalar', bytes: room * used, kind: 'talk' },
    { label: 'Boş yer', bytes: room * (1 - used), kind: 'free' },
  ];
}

/** Why it is so many cards, step by step, with the numbers of this answer. */
export function reasonsOf(s: State, v: View, a: ModelAnswer, shown: Shown & { service: Service }): Reason[] {
  const { load } = v;
  const { card, service } = shown;
  const { fleet, usual } = service;
  const perMinute = arrivalRate(load) * 60;
  const stays = usual.firstS + load.answer / Math.max(1, usual.usualTokS);
  const step = (n: number) => stepUs(fleet.way.cost, { writing: n, context: load.prompt + load.answer / 2 }) / 1000;
  const reading = usual.settles ? 1 - (usual.tokS * step(Math.min(usual.hold, usual.most))) / 1000 : 0;
  const { tp } = fleet.way;
  const one = fleet.copies === 1;
  const split = tp > 1 ? `${one ? 'Model' : 'Bir kopya'} ${num(tp)} karta bölünüyor; kartlar her kelimeyi birlikte hesaplıyor.` : `Modelin tamamı bir karta sığıyor${one ? '' : '; her kart kendi kopyasını çalıştırıyor'}.`;
  const serves = `${one ? (tp > 1 ? `Bu ${num(tp)} kart` : 'Bir kart') : 'Bir kopya'} ${fleet.sure < 1 ? `hesap tutarsa ${rough(fleet.likely / fleet.copies)}` : `rahatça ${rough(fleet.sure / fleet.copies)}`} kişiye bakıyor`;
  const total = one ? '' : `; ${num(fleet.copies)} kopya, ${num(fleet.cards)} kart ediyor${fleet.servers > 1 ? ` (${num(fleet.servers)} sunucu)` : ''}`;
  return [
    {
      title: 'Önemli olan kişi sayısı değil, aynı anda yazılan cevap sayısı',
      text: `${num(load.people)} kişinin her biri en yoğun saatte ortalama ${num(load.perHour, load.perHour < 10 ? 1 : 0)} istek gönderiyor: en yoğun anda dakikada yaklaşık ${rough(perMinute)} istek. ${
        usual.settles ? `Bir cevap ortalama ${seconds(stays)} sürdüğü için${fleet.copies > 1 ? ' her kopyada' : ''} aynı anda ortalama ${rough(usual.mean)}, en yoğun anda ${num(usual.most)} cevap yazılıyor.` : 'Bu kadar isteği kartlar bitiremiyor: her dakika sıraya yenileri ekleniyor.'
      }`,
    },
    {
      title: 'Bellek: model bir kez, her konuşma ayrı ayrı yer kaplar',
      text: `Kartın ${num(card.memoryGB)} GB belleğine önce model yerleşiyor. Kalan yer aynı anda ${num(usual.hold)} konuşma alıyor${usual.settles ? `; en yoğun anda ${num(usual.most)} gerekiyor` : ''}. Yer dolunca yeni istek, biri bitene kadar sırada bekler.`,
      memory: memoryOf(card, service),
    },
    {
      title: 'Hız: kart her adımda herkese birer parça yazar',
      text: `Bir adım tek kişi varken ${num(step(1), 1)} milisaniye${usual.settles && usual.most > 1 ? `, ${num(usual.most)} kişi varken ${num(step(usual.most), 1)} milisaniye` : ''} sürüyor.${
        reading > 0.1 ? ` Yoğun anda kart, zamanının yaklaşık ${percent(reading)} kadarını da araya giren yeni istekleri okumaya harcıyor.` : ''
      } ${
        usual.settles
          ? `Bu yüzden kalabalıkta herkes biraz yavaşlar: tek başına saniyede ${fast(usual.aloneTokS, s.purpose)} alan kişi en yoğun anda ${fast(usual.tokS, s.purpose)} alır.`
          : `Tek kişiye saniyede ${fast(usual.aloneTokS, s.purpose)} yazar, ama bu kadar isteğe yetişemez: sonra gelenler sırada bekler.`
      } İstenen en düşük hız ${fast(load.tokS, s.purpose)}.`,
    },
    {
      title: 'Kaç kart',
      text: `${split} ${serves}${total}. ${limitText(fleet.limit, load, usual.hold, s.purpose)}`,
    },
    {
      title: s.pace ? 'Kendi ölçümünüz' : 'Neden pay bırakıyoruz',
      text: s.pace
        ? `Bir adımın süresi, kendi kartınızda ölçtüğünüz gibi hesabın ${num(s.pace, 2)} katı alındı. Bu yüzden yalnızca ${percent(v.slower - 1)} pay bırakılıyor.`
        : `Süreler, NVIDIA’nın kendi kartlarında ölçüp yayımladığı tablolardan geliyor (vLLM ${a.kernels.engine}, ${day(a.kernels.published)}). Gerçek sunucular bazen daha yavaş olur. “Rahat” demek için her adımı ${percent(SLOWER - 1)} uzun, belleği en dar hâliyle sayıyoruz; hesabın hiç görmediği ölçümlerde güncel sunucuların yaklaşık beşte dördü bu payın içinde kaldı.`,
    },
  ];
}

/** Why the cards shown cannot do the work, and by how much the model is too large for them. */
export function whyNot(s: State, v: View, a: ModelAnswer, shown: Shown): Reason[] {
  const { card, cards } = shown;
  const obstacle = shown.obstacle as Obstacle;
  const text = obstacleText(obstacle, v.load, s.purpose);
  if (obstacle.why !== 'fit') return [{ title: 'Bu kart neden olmuyor', text }];
  const least = [...card.ways].sort((x, y) => x.tp - y.tp)[0];
  // Read from the ways when there is one; else the size of the files is all there is to go by.
  const need = least ? least.tp * (least.weights + least.kept) : (a.model.filesGB - a.model.hostGB) * 1e9;
  const have = (least ? cards : card.perServer) * card.memory;
  const reasons: Reason[] = [
    {
      title: 'Model belleğe sığmıyor',
      text: `Çalışması için modelin tamamı kartların belleğinde durmalı: yaklaşık ${gb(need)}. ${least ? `Seçtiğiniz ${pieces(cards, card.name)}` : `Bir sunucuya takılabilen ${pieces(card.perServer, card.name)}`} ${gb(have)} veriyor.`,
      memory: [{ label: 'Karta sığan', bytes: Math.min(need, have), kind: 'model' }, { label: 'Sığmayan', bytes: Math.max(0, need - have), kind: 'missing' }],
    },
  ];
  if (least) reasons.push({ title: 'Bölünebilir, ama kendi kurallarıyla', text: `Model 1, 2, 4 ya da 8 karta eşit bölünür. Bu kartta en az ${num(least.tp)} parça gerekiyor; o zaman kart başına ${gb(least.weights)} model düşüyor, kalan yer konuşmalara kalıyor.` });
  return reasons;
}

/** What the moving picture shows, for those who cannot make it out by looking. */
export function sceneOf(t: Pick<Traffic, 'each' | 'speed' | 'drowning' | 'copies' | 'runs'>, shown: Shown & { service: Service }): { title: string; text: string } {
  const { tp } = shown.service.fleet.way;
  const { length } = t.runs;
  const parts = [
    `Hesabın canlandırması, ${t.speed > 1 ? `${num(t.speed)} kat hızlandırılmış` : 'gerçek hızında'}. Soldaki her ${t.each > 1.05 ? `nokta yaklaşık ${rough(t.each)} kişi` : 'şekil bir kişi'}; yeşiller cevap alıyor.`,
    'Her istek yer varsa karta gider, yoksa sırada bekler. Karttaki kutular yazılan cevaplardır; doldukça biterler.',
    ...(tp > 1 ? [`Bir kopya için ${num(tp)} kart birlikte çalışıyor.`] : []),
    ...(t.copies > length ? [`${num(t.copies)} ${tp > 1 ? 'kopyadan' : 'karttan'} ${num(length)} tanesi gösteriliyor.`] : []),
    ...(t.drowning ? ['İstekler, bitirildiklerinden hızlı geliyor: sıra hiç erimiyor.'] : []),
  ];
  return { title: t.drowning ? 'En yoğun dakikalarda sıra böyle büyür' : 'En yoğun dakikalar böyle geçer', text: parts.join(' ') };
}

/** A line about the model: "117 milyar parametre · 4 bit (MXFP4) · cevaptan önce düşünür". */
export function modelLine(m: ModelInfo): string {
  return [`${parameters(m.paramsB)} parametre`, FORMAT[m.format] ?? m.format, m.thinks && 'cevaptan önce düşünür', m.vision && 'görsel de okur'].filter(Boolean).join(' · ');
}

/** Whether the engine runs the model, and from which release on. */
export function engineText({ listed, recipe, compatChecked }: Pick<ModelInfo, 'listed' | 'recipe' | 'compatChecked'>): string {
  const known = listed && `vLLM ${listed.version}; ${listed.known ? 'kendi listesine göre bu model türünü çalıştırıyor' : 'kendi listesinde bu model türü yok'}.`;
  const from = recipe?.from && `En az ${recipe.from} sürümü gerekir.`;
  const unchecked = !compatChecked && !recipe?.tried.length && 'Bu tür çok yeni olduğu için karta özel kuralları henüz doğrulanmadı.';
  return [known, from, unchecked].filter(Boolean).join(' ') || 'vLLM; sürüm listesi şu an okunamıyor.';
}

/** What guessing words ahead gave on servers measured with and without it (docs/web.md). */
const DRAFTS = ' Tarifte bir de hızlandırma ayarı var (speculative decoding): küçük bir yardımcı sonraki kelimeleri tahmin eder, model onları topluca denetler. Yayımlanmış ölçümlerde tek kişiye yaklaşık 2 kat, kalabalıkta 1,2–1,5 kat hız kazandırdı. Bu hesap onu saymaz; açarsanız kazancı üstüne eklenir.';

/** Where the engine's team ran the model themselves, seen from the card chosen. */
export function recipeText(recipe: NonNullable<ModelInfo['recipe']>, card: Pick<CardAnswer, 'name' | 'tried'>): string {
  const last = `${recipe.updated ? ` Son güncelleme ${day(recipe.updated)}.` : ''}${recipe.drafts ? DRAFTS : ''}`;
  if (recipe.tried.length === 0) return `Modeli NVIDIA kartlarında uçtan uca denediklerini yazmıyorlar.${last}`;
  const here = !card.tried ? '' : card.tried.own ? ` ${card.name} bunlardan biri.` : ` ${card.name}, ${card.tried.name} ile aynı kuşaktan.`;
  return `Uçtan uca denedikleri: ${recipe.tried.join(', ')}.${here}${last}`;
}

/** What to know about the start command. */
export function startText(m: Pick<ModelInfo, 'hub'>, card: Pick<CardAnswer, 'start'>, copies: number): string {
  const args = card.start?.args ?? [];
  return [
    copies > 1 && `Bu komut bir kopya içindir. ${num(copies)} kopyanın her birini kendi kartlarında (CUDA_VISIBLE_DEVICES) ve kendi kapısında başlatın, önlerine bir yük dağıtıcı koyun.`,
    m.hub === 'modelscope' && 'Model ModelScope’tan indirilir; vLLM’i pip ile kurduysanız önce “pip install modelscope” gerekir.',
    args.length > 0 && 'Sondaki ayarlar vLLM ekibinin bu model için yazdığı tariften geliyor.',
    card.start?.id !== undefined && 'vLLM ekibi bu kartta modelin aynı boydaki başka dosyalarını kullanıyor; komutta onların adı var.',
    args.includes('--trust-remote-code') && '“--trust-remote-code” modelin yayıncısının yazdığı kodu da çalıştırır: yalnızca güvendiğiniz bir yayıncıysa kullanın.',
    'Bellek payını (--gpu-memory-utilization) vLLM 0.34 ve sonrası kendisi en iyi ayarlar; vermeyin.',
  ].filter(Boolean).join(' ');
}

export const TERMS: [string, string][] = [
  ['Kart (GPU)', 'Modeli çalıştıran işlemci. Kendi belleği vardır; model ve konuşmalar oraya sığmak zorundadır.'],
  ['Token', 'Modelin okuyup yazdığı kelime parçası. Türkçede bir kelime ortalama iki token eder.'],
  ['Kopya', 'Modelin tek başına çalışan bir örneği. Büyük modellerde bir kopya birden çok karta bölünür; kopya sayısı arttıkça daha çok kişiye bakılır.'],
  ['Konuşma belleği (KV cache)', 'Modelin her konuşma için kart belleğinde tuttuğu notlar. Konuşma uzadıkça büyür; dolunca yeni istekler bekler.'],
  ['En yoğun an', 'Günün en kalabalık saatinin en kalabalık beş dakikası. Hesap bu ana göre yapılır; günün kalanında herkes daha hızlı cevap alır.'],
  ['vLLM', 'Modeli kartta çalıştırıp isteklere cevap veren açık kaynak sunucu yazılımı.'],
];
