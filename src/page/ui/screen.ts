/** One person's screen in real time: the question goes, the model reads and thinks, the words come at the computed speed. */
import type { Purpose } from '../../sizing/load';
import { fast, seconds, WORDS } from '../text';
import { h, show } from './dom';

const TALK: Record<Purpose, { ask: string; reply: string }> = {
  chat: {
    ask: 'Yarınki toplantı için kısa bir gündem hazırlar mısın?',
    reply:
      'Elbette. Yarınki toplantı için şöyle bir akış öneririm. Önce geçen haftanın kararlarını beş dakikada gözden geçirelim. Ardından satış ekibi yeni müşterileri ve bekleyen teklifleri anlatsın. Üçüncü maddede ürün takvimindeki gecikmeyi ve nedenlerini konuşalım. Son olarak herkes gelecek haftanın tek önceliğini söylesin. Toplam otuz dakikayı geçmemesi için her maddeye bir süre koydum. İsterseniz bunu takvim davetine ekleyebileceğiniz kısa bir metne çevireyim.',
  },
  documents: {
    ask: 'Bu 30 sayfalık bakım sözleşmesini özetler misin?',
    reply:
      'Sözleşme, iki şirket arasında üç yıllık bir bakım hizmetini düzenliyor. Hizmet alan taraf her ay sabit bir ücret ödüyor; yedek parçalar ayrıca faturalanıyor. Arıza bildirildiğinde dört saat içinde yanıt, bir iş günü içinde çözüm sözü verilmiş. Süre aşılırsa o ayın ücretinden kesinti yapılıyor. Taraflar altı ay önceden haber vererek ayrılabiliyor. Dikkat edilmesi gereken nokta, dokuzuncu maddedeki yıllık fiyat artışının bir üst sınırının olmaması.',
  },
  code: {
    ask: 'Testler neden geçmiyor? Bulup düzelt.',
    reply:
      'Testleri çalıştırdım; ikisi tarih karşılaştırmasında kalıyor. Sorun, tarihin yerel saatle okunup evrensel saatle karşılaştırılması. tarih.ts dosyasında okuma satırını düzelttim ve aynı hatayı yapan bir yer daha buldum, onu da değiştirdim. Şimdi bütün testler geçiyor. Gece yarısına denk gelen bir kayıt için ayrı bir test ekledim. Değişiklik iki dosyada, toplam on bir satır.',
  },
};

export interface Pacing {
  purpose: Purpose;
  /** Seconds until the first token, tokens of thinking before the answer, tokens a second. */
  firstS: number;
  thinking: number;
  tokS: number;
}
/** The queue only grows: nobody can say when the answer comes. */
export type Never = Pick<Pacing, 'purpose'> & { never: true };

/** Longest wait shown as it is; a longer one is passed quickly, and said so. */
const PATIENCE = 4;
/** Seconds the finished answer stays before it begins again. */
const REST = 5;

export function screenOf(box: HTMLElement): { play(p: Pacing | Never, moving: boolean): void; pause(on: boolean): void } {
  const reply = h('p', { class: 'bubble reply' });
  const ask = h('p', { class: 'bubble ask' });
  const note = h('p', { class: 'small muted' });
  show(box, ask, reply, note);
  let timer = 0;
  let now: Pacing | Never | undefined;
  let paused = false;
  let round = 0;

  const say = (text: string, busy = false) => {
    reply.classList.toggle('busy', busy);
    reply.textContent = text;
  };
  const wait = (s: number) => new Promise<void>((done) => (timer = window.setTimeout(done, s * 1000)));

  /** Plays until something else is to be shown: then `over` is true after a wait. */
  const run = async (p: Pacing | Never) => {
    const mine = ++round;
    const over = () => mine !== round;
    /** Counts the seconds something takes, faster than they pass when they are many. */
    const count = async (what: string, real: number) => {
      const shown = Math.min(PATIENCE, real);
      const from = performance.now();
      for (let share = 0; share < 1 && !over(); share = (performance.now() - from) / 1000 / shown) {
        say(real < 1 ? `${what}…` : `${what}… ${seconds(Math.max(0.1, share * real))}`, true);
        await wait(Math.min(0.1, shown));
      }
    };
    if ('never' in p) {
      for (const from = performance.now(); !over(); await wait(1)) say(`Sırada bekliyor… ${seconds(1 + (performance.now() - from) / 1000)}`, true);
      return;
    }
    const list = TALK[p.purpose].reply.split(' ');
    const perWord = 1 / (p.tokS * WORDS);
    for (;;) {
      await count('Soru okunuyor', p.firstS);
      if (over()) return;
      if (p.thinking > 0) await count('Düşünüyor', p.thinking / p.tokS);
      if (over()) return;
      const from = performance.now();
      for (let n = 0; n < list.length; ) {
        n = Math.min(list.length, Math.floor((performance.now() - from) / 1000 / perWord) + 1);
        say(list.slice(0, n).join(' '));
        await wait(Math.max(0.03, perWord));
        if (over()) return;
      }
      await wait(REST);
      if (over()) return;
    }
  };
  const begin = () => {
    clearTimeout(timer);
    round++;
    if (!now) return;
    if (!paused) void run(now);
    else if ('never' in now) say('Sırada bekliyor…', true);
    else say(TALK[now.purpose].reply);
  };

  return {
    play(p, moving) {
      now = p;
      paused = !moving;
      ask.textContent = TALK[p.purpose].ask;
      if ('never' in p) note.textContent = 'Sıra sürekli uzadığı için cevabın ne zaman başlayacağı söylenemez: sonra gelen, öncekinden daha uzun bekler.';
      else {
        const thinkS = p.thinking / p.tokS;
        note.textContent = `Yazı, hesaplanan hızla akıyor: saniyede ${fast(p.tokS, p.purpose)}.${Math.max(p.firstS, thinkS) > PATIENCE ? ` Gerçekte cevap yaklaşık ${seconds(p.firstS + thinkS)} sonra başlar; burada bekleyiş hızlandırıldı.` : ''}`;
      }
      begin();
    },
    pause(on) {
      if (on === paused) return;
      paused = on;
      begin();
    },
  };
}
