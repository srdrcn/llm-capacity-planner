/** One person's screen in real time: the question goes, the model reads and thinks, the words come at the computed speed. */
import type { Purpose } from '../../sizing/load';
import { seconds, words, WORDS } from '../text';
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

/** Longest wait shown as it is; a longer one is passed quickly, and said so. */
const PATIENCE = 4;

export function screenOf(box: HTMLElement): { play(p: Pacing | undefined, moving: boolean): void; pause(on: boolean): void } {
  const reply = h('p', { class: 'bubble reply' });
  const ask = h('p', { class: 'bubble ask' });
  const note = h('p', { class: 'small muted' });
  show(box, ask, reply, note);
  let timer = 0;
  let now: Pacing | undefined;
  let paused = false;
  let round = 0;

  const say = (text: string, busy = false) => {
    reply.classList.toggle('busy', busy);
    reply.textContent = text;
  };
  const wait = (s: number) => new Promise<void>((done) => (timer = window.setTimeout(done, s * 1000)));

  const run = async () => {
    const mine = ++round;
    const p = now as Pacing;
    const list = TALK[p.purpose].reply.split(' ');
    const thinkS = p.thinking / p.tokS;
    for (;;) {
      say('Soru okunuyor…', true);
      await wait(Math.min(PATIENCE, Math.max(0.3, p.firstS)));
      if (mine !== round) return;
      if (thinkS > 0.5) {
        const shown = Math.min(PATIENCE, thinkS);
        const from = performance.now();
        for (let share = 0; share < 1; share = (performance.now() - from) / 1000 / shown) {
          say(`Düşünüyor… ${seconds(Math.max(0.1, share * thinkS))}`, true);
          await wait(0.1);
          if (mine !== round) return;
        }
      }
      const perWord = 1 / (p.tokS * WORDS);
      const from = performance.now();
      for (let n = 0; n < list.length; ) {
        n = Math.min(list.length, Math.floor((performance.now() - from) / 1000 / perWord) + 1);
        say(list.slice(0, n).join(' '));
        await wait(Math.max(0.03, perWord));
        if (mine !== round) return;
      }
      await wait(5);
      if (mine !== round) return;
    }
  };

  return {
    play(p, moving) {
      now = p;
      clearTimeout(timer);
      round++;
      if (!p) return void (box.hidden = true);
      box.hidden = false;
      ask.textContent = TALK[p.purpose].ask;
      const thinkS = p.thinking / p.tokS;
      note.textContent = `Yazı, hesaplanan hızla akıyor: saniyede ${words(p.tokS)} kelime.${thinkS > PATIENCE ? ` Gerçekte önce yaklaşık ${seconds(thinkS)} düşünür; burada hızlandırıldı.` : ''}`;
      paused = !moving;
      if (paused) say(TALK[p.purpose].reply);
      else void run();
    },
    pause(on) {
      if (on === paused || !now) return;
      paused = on;
      clearTimeout(timer);
      round++;
      if (on) say(TALK[now.purpose].reply);
      else void run();
    },
  };
}
