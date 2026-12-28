/**
 * What the page says, in plain Turkish: numbers written as people read them, and a sentence for every outcome. Sentences
 * are built so that no ending has to follow a name or a number.
 */
import { arrivalRate, type Load, type Purpose } from '../sizing/load';
import { SLOWER, type Limit, type Verdict } from '../sizing/size';
import { stepUs } from '../sizing/step';
import { partsOf, type Service } from '../sizing/advice';
import type { CardAnswer, ModelAnswer, ModelInfo, Problem } from '../web/model';
import { monthsToEven, type Obstacle, type Shown, type View } from './view';
import type { State } from './state';

export const num = (x: number, digits = 0): string => x.toLocaleString('tr-TR', { maximumFractionDigits: digits });
/** An estimate is good for two figures: 1.069 is said as 1.100. */
export const rough = (x: number): string => num(x < 100 ? x : Number(x.toPrecision(2)), x < 10 ? 1 : 0);
export const usd = (x: number): string => `${num(x < 10_000 ? Number(x.toPrecision(3)) : Number(x.toPrecision(4)), x < 10 ? 2 : 0)} $`;
export const gb = (bytes: number): string => `${num(bytes / 1e9, bytes < 1e10 ? 1 : 0)} GB`;
export const percent = (share: number): string => `%${num(share * 100)}`;

/** A token is about half a Turkish word; people read about three and a half words a second. */
export const WORDS = 0.5;
const READING = 3.5;
export const words = (tokens: number): string => rough(tokens * WORDS);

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

export const SIZE = {
  small: { title: 'Küçük', text: 'Hızlı ve ucuz; özet, basit sorular' },
  medium: { title: 'Orta', text: 'Çoğu iş için dengeli' },
  large: { title: 'Büyük', text: 'Zor işler; çok kart ister' },
} as const;

export const FORMAT: Record<string, string> = {
  bf16: 'tam boy (BF16)',
  fp8: '8 bit (FP8)',
  int8: '8 bit (INT8)',
  int4: '4 bit (INT4)',
  nvfp4: '4 bit (NVFP4)',
  mxfp4: '4 bit (MXFP4)',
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

export const VERDICT: Record<Verdict, { icon: string; title: string }> = {
  sure: { icon: '✓', title: 'Rahat' },
  likely: { icon: '!', title: 'Sınırda' },
  short: { icon: '✕', title: 'Yetmez' },
};

const pieces = (cards: number, name: string) => `${num(cards)} adet ${name}`;

/** Why a number of cards cannot do the work at all, and what would help. */
export function obstacleText(o: Obstacle, l: Load): string {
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
      return `Tek kişi kullansa bile istenen en düşük hıza (${words(l.tokS)} kelime/sn) ulaşılamıyor. Daha hızlı bir kart ya da daha küçük bir model seçin.`;
    case 'wait':
      return `İlk kelime, istenen süre içinde (${seconds(l.waitS)}) gelmiyor. Daha hızlı bir kart seçin.`;
  }
}

export interface Headline {
  title: string;
  verdict?: Verdict;
  text: string;
  /** The number of cards that would be enough, when the one shown is not (for certain). */
  fix?: number;
}

export function headlineOf(s: State, v: View): Headline {
  const { shown, load } = v;
  if (!shown) {
    const cheapest = v.options[0];
    const enough = cheapest && (cheapest.sure ?? cheapest.likely);
    if (s.mode === 'budget' && cheapest && enough)
      return { title: 'Bu bütçe yetmiyor', verdict: 'short', text: `En ucuz çözüm ${pieces(enough.cards, cheapest.card.name)}${cheapest.usd === undefined ? '' : `: yaklaşık ${usd(s.pay === 'rent' ? cheapest.usd * 730 : cheapest.usd)}${s.pay === 'rent' ? ' / ay' : ''}`}.` };
    return { title: 'Önerilen kartların hiçbiri bu işe yetmiyor', verdict: 'short', text: 'Daha küçük bir model seçin ya da varsayımlardan en düşük hızı veya en uzun isteği azaltın.' };
  }
  const { card, cards, service, obstacle, option } = shown;
  const what = pieces(cards, card.name);
  const enough = option.sure?.cards;
  const fix = enough !== undefined && enough > cards ? { fix: enough } : {};
  if (!service) return { title: `${what} bu iş için kullanılamaz`, verdict: 'short', text: obstacleText(obstacle as Obstacle, load), ...fix };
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

/** "330 – 510", or one number when both say the same. */
export function range(least: number, most: number): string {
  const [a, b] = [rough(least), rough(most)];
  return a === b ? a : `${a} – ${b}`;
}

export interface Tile {
  label: string;
  value: string;
  text: string;
}

const NEVER = 'İstekler, bitirildiklerinden hızlı geliyor: sıra hiç erimez.';

export function tilesOf(s: State, v: View, shown: Shown & { service: Service }): Tile[] {
  const { load } = v;
  const { fleet, usual } = shown.service;
  const out: Tile[] = [{ label: 'Kaç kişiye yeter', value: range(fleet.sure, fleet.likely), text: s.pace ? 'Alt sayı, kendi ölçümünüze küçük bir pay bırakır.' : `Alt sayı, sunucu hesaptan ${percent(v.slower - 1)} yavaş çıksa bile yeter.` }];
  const agent = s.purpose === 'code';
  if (!usual.settles) out.push({ label: 'Yoğun anda hız', value: '—', text: NEVER }, { label: agent ? 'Bir adımın süresi' : 'İlk kelimeye kadar', value: '—', text: 'Bekleme sürekli uzar.' });
  else if (agent) {
    out.push(
      { label: 'Yoğun anda hız', value: `${rough(usual.tokS)} token/sn`, text: `Her geliştiricinin aracı için; çoğu zaman ${rough(usual.usualTokS)}.` },
      { label: 'Bir adımın süresi', value: seconds(usual.firstS + load.answer / usual.usualTokS), text: `Aracın her sorusu ortalama bu kadar sürer; ilk kelime ${seconds(usual.firstS)} içinde gelir.` },
    );
  } else {
    const thinking = load.thinking / usual.usualTokS;
    out.push(
      { label: 'Yoğun anda hız', value: `${words(usual.tokS)} kelime/sn`, text: `Okuma hızının yaklaşık ${rough((usual.tokS * WORDS) / READING)} katı; çoğu zaman ${words(usual.usualTokS)}.` },
      thinking > 1
        ? { label: 'Cevabın başlaması', value: seconds(usual.firstS + thinking), text: `Bunun yaklaşık ${seconds(thinking)} kadarında model cevaptan önce düşünür.` }
        : { label: 'İlk kelimeye kadar', value: seconds(usual.firstS), text: 'Soru uzadıkça artar.' },
    );
  }
  out.push(costTile(s, shown));
  return out;
}

/** Kilowatts of the cards at full load. */
export const kilowatts = (card: Pick<CardAnswer, 'powerW'>, cards: number): string => `${num((card.powerW * cards) / 1000, 1)} kW`;

function costTile(s: State, shown: Shown): Tile {
  const { buyUsd, rentUsd, card, cards } = shown;
  const even = monthsToEven(shown);
  if (s.pay === 'rent')
    return rentUsd === undefined
      ? { label: 'Aylık kira', value: '—', text: `Baktığımız bulutlarda bu kartı kiralayan yok. Satın alma: ${usd(buyUsd)}.` }
      : { label: 'Aylık kira', value: usd(rentUsd), text: `Kart başına saatte ${usd(rentUsd / cards / 730)}. ${even === undefined ? '' : `Satın almak (${usd(buyUsd)}) yaklaşık ${num(even)} ayda kendini öder; elektrik ve sunucu hariç.`}` };
  return { label: 'Kartların bedeli', value: usd(buyUsd), text: `Liste fiyatı; sunucu ve elektrik (en çok ${kilowatts(card, cards)}) hariç.${rentUsd === undefined ? '' : ` Kiralansa ayda ${usd(rentUsd)}.`}` };
}

/** What keeps the cards from serving more people. */
export function limitText(limit: Limit, l: Load, hold: number): string {
  return {
    size: 'Sınırı bellek koyuyor: en uzun istek ancak sığıyor.',
    memory: `Sınırı bellek koyuyor: bir kopyada aynı anda en çok ${num(hold)} konuşmaya yer var.`,
    speed: `Sınırı hız koyuyor: daha fazla kişide kelimeler saniyede ${words(l.tokS)} kelimenin altına iner.`,
    wait: `Sınırı bekleme koyuyor: daha fazla kişide ilk kelime ${seconds(l.waitS)} sınırını aşar.`,
  }[limit];
}

/** Things to know before buying; the most important first. */
export function notesOf(a: ModelAnswer, v: View, shown: Shown): string[] {
  const { card, cards, service, option } = shown;
  const notes: string[] = [];
  if (service && service.fleet.cards < cards) notes.push(`Model ${num(service.fleet.way.tp)} karta bölündüğü için ${num(cards - service.fleet.cards)} kart boşta kalıyor.`);
  if (card.soldIn > 1) notes.push(`${card.name} tek tek satılmaz: ${num(card.soldIn)} kartlık sunucu olarak alınır (yaklaşık ${usd(card.soldIn * card.priceUsd)}). Kiralarsanız istediğiniz kadar kart alabilirsiniz.`);
  if (service && card.partial) notes.push('vLLM bu modeli bu kartta çalıştırıyor, ama daha az denenmiş bir yoldan. Satın almadan önce kiralık bir kartta deneyin.');
  if (service && card.measured && !card.measured.own) notes.push(`${card.name} için yayımlanmış ölçüm yok; süreler aynı kuşaktan ölçülmüş bir karttan, bellek hızı ve işlem gücü oranıyla hesaplandı.`);
  if (service?.fleet.way.small) notes.push('Konuşmalar bellekte yarı boyda (FP8) tutuluyor; başlatma komutuna bunun ayarı eklendi. Cevaplardaki fark çoğu işte görülmez.');
  if (a.model.hostGB > 1) notes.push(`Modelin kelime tabloları kartta değil sunucunun kendi belleğinde durur: her kopya için yaklaşık ${num(a.model.hostGB)} GB boş RAM gerekir.`);
  if (!a.model.compatChecked) notes.push('Bu model türü için uyumluluk kuralımız yok: vLLM’in çalıştırdığını önce küçük bir denemeyle doğrulayın.');
  if (service && option.sure === undefined && service.verdict !== 'sure') notes.push('Bu kartla, sayısı ne olursa olsun, kötü ihtimalde istenen hız tutmuyor.');
  if (v.load.longest === a.model.maxTokens) notes.push(`Model en çok ${num(a.model.maxTokens)} token okuyabiliyor; daha uzun istekler kısaltıldı.`);
  return notes;
}

export interface Reason {
  title: string;
  text: string;
  /** The memory of one card, drawn as a bar under the text. */
  memory?: { label: string; bytes: number; kind: 'model' | 'work' | 'talk' | 'free' }[];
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
  const copies = num(fleet.copies);
  const split = fleet.way.tp === 1 ? 'Modelin tamamı bir karta sığıyor; her kart kendi kopyasını çalıştırıyor.' : `Bir kopya ${num(fleet.way.tp)} karta bölünüyor; kartlar her kelimeyi birlikte hesaplıyor.`;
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
      text: `Bir adım tek kişi varken ${num(step(1), 1)} milisaniye${usual.settles && usual.most > 1 ? `, ${num(usual.most)} kişi varken ${num(step(usual.most), 1)} milisaniye` : ''} sürüyor. Bu yüzden kalabalıkta herkes biraz yavaşlar: tek başına saniyede ${words(usual.aloneTokS)} kelime alan kişi${usual.settles ? ` en yoğun anda ${words(usual.tokS)} kelime alır` : ' kalabalıkta sıraya girer'}. İstenen en düşük hız ${words(load.tokS)}.`,
    },
    {
      title: 'Kaç kart',
      text: `${split} Bir kopya rahatça ${rough(fleet.sure / fleet.copies)} kişiye bakıyor; ${copies} kopya, ${num(fleet.cards)} kart ediyor${fleet.servers > 1 ? ` (${num(fleet.servers)} sunucu)` : ''}. ${limitText(fleet.limit, load, usual.hold)}`,
    },
    {
      title: s.pace ? 'Kendi ölçümünüz' : 'Neden pay bırakıyoruz',
      text: s.pace
        ? `Bir adımın süresi, kendi kartınızda ölçtüğünüz gibi hesabın ${num(s.pace, 2)} katı alındı. Bu yüzden yalnızca ${percent(v.slower - 1)} pay bırakılıyor.`
        : `Süreler, NVIDIA’nın kendi kartlarında ölçüp yayımladığı tablolardan geliyor (${a.kernels.version}, ${day(a.kernels.published)}). Gerçek sunucular bazen daha yavaş olur. “Rahat” demek için her adımı ${percent(SLOWER - 1)} uzun, belleği en dar hâliyle sayıyoruz; hesabın hiç görmediği ölçümlerde güncel sunucuların yaklaşık beşte dördü bu payın içinde kaldı.`,
    },
  ];
}

/** A line about the model: "117 milyar parametre · 4 bit (MXFP4) · ModelScope". */
export function modelLine(m: ModelInfo): string {
  const size = m.paramsB >= 1000 ? `${num(m.paramsB / 1000, 2)} trilyon` : `${rough(m.paramsB)} milyar`;
  return [`${size} parametre`, FORMAT[m.format] ?? m.format, m.thinks && 'cevaptan önce düşünür', m.vision && 'görsel de okur', m.source].filter(Boolean).join(' · ');
}

/** The command that starts one copy. */
export function commandOf(m: ModelInfo, l: Load, way: { tp: number; small: boolean }): string {
  return ['vllm serve', m.id, ...(way.tp > 1 ? [`--tensor-parallel-size ${way.tp}`] : []), `--max-model-len ${Math.round(l.longest)}`, ...(way.small ? ['--kv-cache-dtype fp8'] : [])].join(' ');
}

export const TERMS: [string, string][] = [
  ['Kart (GPU)', 'Modeli çalıştıran işlemci. Kendi belleği vardır; model ve konuşmalar oraya sığmak zorundadır.'],
  ['Token', 'Modelin okuyup yazdığı kelime parçası. Türkçede bir kelime ortalama iki token eder.'],
  ['Kopya', 'Modelin tek başına çalışan bir örneği. Büyük modellerde bir kopya birden çok karta bölünür; kopya sayısı arttıkça daha çok kişiye bakılır.'],
  ['Konuşma belleği (KV cache)', 'Modelin her konuşma için kart belleğinde tuttuğu notlar. Konuşma uzadıkça büyür; dolunca yeni istekler bekler.'],
  ['En yoğun an', 'Günün en kalabalık saatinin en kalabalık beş dakikası. Hesap bu ana göre yapılır; günün kalanında herkes daha hızlı cevap alır.'],
  ['vLLM', 'Modeli kartta çalıştırıp isteklere cevap veren açık kaynak sunucu yazılımı.'],
];
