/**
 * The page in a real browser, with answers of the service kept in test/fixtures/answers: that it draws, that every
 * control changes the answer and the address, and that nothing is thrown on the way. What it says and works out is
 * tested in test/page; here only what those cannot see. Left out where there is no Chrome.
 */
import { writeFileSync } from 'node:fs';
import { createServer, type Server } from 'node:http';
import type { AddressInfo } from 'node:net';
import path from 'node:path';
import { afterAll, afterEach, beforeAll, describe, expect, it } from 'vitest';
import { pageHtml } from '../../scripts/page.mjs';
import type { Suggestions } from '../../src/web/discover';
import type { Status } from '../../src/page/ui/app';
import { answerOf, type Sample } from '../helpers/answers';
import { chromePath, startChrome, type Chrome, type Tab } from '../helpers/browser';
import { tempFolder } from '../helpers/catalog';

const SAMPLES: Record<string, Sample> = { 'Qwen/Qwen3.5-9B': 'qwen3.5-9b', 'openai/gpt-oss-120b': 'gpt-oss-120b', 'zai-org/GLM-5': 'glm-5' };
const listed = (id: string, paramsB: number) => ({ id, license: 'apache-2.0', paramsB, createdAt: '2026-02-27T00:00:00Z', popularity: 1000 });
const [NINE, OSS_MODEL, GLM] = [listed('Qwen/Qwen3.5-9B', 9), listed('openai/gpt-oss-120b', 117), listed('zai-org/GLM-5', 744)];
const NOTHING = { count: 0, most: [] };
const SUGGESTED: Suggestions = { sources: ['ModelScope', 'Hugging Face'], partly: ['ModelScope'], tried: true, leftOut: { old: { count: 268, most: ['openai/gpt-oss-20b'] }, untried: { count: 1, most: ['lab/New-9B'] }, other: NOTHING, copy: NOTHING, small: NOTHING, replaced: NOTHING }, readAt: '2026-12-28T06:00:00Z', downloaded: [OSS_MODEL, NINE, GLM], newest: [GLM, ...['a', 'b', 'c', 'd'].map((x) => listed(`lab/${x}-30B`, 30)), NINE] };
const STATUS: Status = {
  models: ['ModelScope', 'Hugging Face'],
  cards: { count: 32, readAt: '2026-12-28T06:00:00Z' },
  kernels: { engine: '0.24.0', published: '2026-09-18' },
  accuracy: [{ site: 'A site', page: 'https://example.com/', on: '2026-12-28', runs: 416, models: 3, cards: 4, typical: 0.081, wide: 0.146, ratio: 0.958 }],
  engine: { checked: '0.31.0', checkedOn: '2026-10-15', latest: '0.36.0' },
};
const OSS = 'model=openai/gpt-oss-120b&is=sohbet&kisi=200';

const home = tempFolder('page-e2e-');
let site: Server;
let chrome: Chrome;
let base = '';
let tab: Tab;
/** Set while the service is to fail. */
let down = false;

/** The page with these choices, once its answer is drawn. */
async function opened(hash = '', drawn = '.tile'): Promise<Tab> {
  await tab.open(`${base}/${hash && `#${hash}`}`);
  await tab.until(`!!document.querySelector(${JSON.stringify(drawn)})`);
  return tab;
}
const address = () => tab.run<string>('decodeURIComponent(location.hash)');
/** Waits for the address to say so: what is typed or pressed is drawn with the next picture. */
const addressHas = (part: string) => tab.until(`decodeURIComponent(location.hash).includes(${JSON.stringify(part)})`);
const headline = () => tab.text('#headline h2');
const headlineHas = (part: string) => tab.until(`document.querySelector('#headline h2')?.innerText.includes(${JSON.stringify(part)})`);
const says = (selector: string, part: string) => tab.until(`document.querySelector(${JSON.stringify(selector)})?.innerText.includes(${JSON.stringify(part)})`);

describe.skipIf(!chromePath)('the page in a browser', () => {
  beforeAll(async () => {
    const html = await pageHtml();
    site = createServer((req, res) => {
      const url = new URL(req.url as string, 'http://site');
      const json = (body: unknown, status = 200) => res.writeHead(status, { 'content-type': 'application/json' }).end(JSON.stringify(body));
      if (url.pathname === '/') return void res.writeHead(200, { 'content-type': 'text/html; charset=utf-8' }).end(html);
      if (down) return void json({ problem: 'unreachable' }, 503);
      if (url.pathname === '/api/status') return void json(STATUS);
      if (url.pathname === '/api/models') return void json(url.searchParams.has('q') ? { source: 'ModelScope', models: [GLM] } : SUGGESTED);
      const id = url.searchParams.get('id') ?? '';
      const sample = id.startsWith('lab/') ? 'qwen3.5-9b' : SAMPLES[id];
      return void (sample ? json(answerOf(sample)) : json({ problem: 'not-found' }, 404));
    });
    await new Promise<void>((done) => site.listen(0, '127.0.0.1', done));
    base = `http://127.0.0.1:${(site.address() as AddressInfo).port}`;
    chrome = await startChrome();
    tab = await chrome.tab();
    await tab.as(1280, 900);
  }, 60_000);
  afterAll(async () => {
    await chrome.close();
    site.close();
    home.cleanup();
  });
  afterEach(() => {
    const errors = tab.errors.splice(0);
    down = false;
    expect(errors).toEqual([]);
  });

  it('shows an answer at once, with nothing chosen: the cards, four numbers, a moving picture and the reasons', async () => {
    await opened();
    expect(await headline()).toMatch(/^200 kişi için \d+ adet .+ yeter$/);
    expect(await tab.run<number>("document.querySelectorAll('.tile').length")).toBe(4);
    expect(await tab.run<number>("document.querySelectorAll('ol.why > li').length")).toBe(5);
    // The three proposed models, one of them chosen; people and purpose as the calculation begins with them.
    expect(await tab.run("[...document.querySelectorAll('#models .name')].map((e) => e.innerText)")).toEqual(['gpt-oss-120b', 'Qwen3.5-9B', 'GLM-5']);
    expect(await tab.run("[document.querySelectorAll('#models input:checked').length, document.querySelector('#people').value]")).toEqual([1, '200']);
    // Two pictures a little apart are not the same.
    const picture = "(() => { const c = document.querySelector('#stage'); return c.toDataURL(); })()";
    const first = await tab.run<string>(picture);
    await tab.until(`${picture} !== ${JSON.stringify(first)}`);
    await tab.click('#pause');
    expect(await tab.text('#pause')).toBe('Oynat');
    const still = await tab.run<string>(picture);
    await tab.run('new Promise((done) => setTimeout(done, 300))');
    expect((await tab.run<string>(picture)) === still).toBe(true);
  });

  it('the models by downloads or by age, a few at first', async () => {
    await opened();
    const names = () => tab.run<string[]>("[...document.querySelectorAll('#models .name')].map((e) => e.innerText)");
    expect(await tab.run("document.querySelector('#modelMore').hidden")).toBe(true);
    await tab.click('input[name=order][value=newest]');
    // The chosen model stays in sight when the other list does not have it.
    expect(await names()).toEqual(['gpt-oss-120b', 'GLM-5', 'a-30B', 'b-30B', 'c-30B', 'd-30B']);
    await tab.click('#modelMore');
    expect(await names()).toEqual(['gpt-oss-120b', 'GLM-5', 'a-30B', 'b-30B', 'c-30B', 'd-30B', 'Qwen3.5-9B']);
    await tab.click('#models input[value="zai-org/GLM-5"]');
    await addressHas('model=zai-org/GLM-5');
    await tab.until("document.querySelectorAll('#models .name').length === 6");
  });

  it('says how the models are chosen and names those left out', async () => {
    await opened();
    await tab.click('#modelRules summary');
    const said = await tab.run<string>("document.querySelector('#modelRules').innerText");
    expect(said).toContain('ModelScope ve Hugging Face');
    expect(await tab.run('document.querySelector("#modelNote").innerText')).toContain('ModelScope şu an tam cevap vermiyor: liste eksik olabilir');
    expect(said).toContain('Bir yıldan eski (268): gpt-oss-20b…');
    expect(said).toContain('vLLM ekibi denememiş (1): New-9B.');
    expect(said).not.toContain('Başkasının');
  });

  it('more or fewer cards, other people, another purpose: each changes the answer and the address', async () => {
    await opened(OSS);
    expect(await headline()).toBe('200 kişi için 1 adet RTX PRO 6000 yeter');
    await tab.click('#controls [aria-label="Bir kart artır"]');
    await addressHas('adet=2');
    await headlineHas('2 adet');
    await tab.fill('#people', '3000');
    await addressHas('kisi=3000');
    await headlineHas('3.000 kişi için 2 adet');
    // The number that would do is one press away.
    await tab.click('#headline button.main');
    await tab.until("document.querySelector('#headline .badge').innerText.includes('Rahat')");
    await tab.click('input[name=purpose][value=code]');
    await addressHas('is=kod');
    await says('#tiles', 'Bir adımın süresi');
    await tab.click('input[name=mode][value=budget]');
    await tab.fill('#usd', '500');
    await headlineHas('Bu bütçe yetmiyor');
    await tab.click('input[name=mode][value=own]');
    await says('#tiles', 'Elektrik');
  });

  it('what is typed for a price is used, and all can be taken back', async () => {
    await opened(OSS);
    await tab.click('#tiles button.link');
    await tab.fill('#cardPrice', '16000');
    await addressHas('fiyat=rtx-pro-6000-ws:16000');
    await tab.fill('#serverPrice', '0');
    await addressHas('sunucu=0');
    await tab.run("[...document.querySelectorAll('#ask button')].find((b) => b.innerText === 'Hepsini başa al').click()");
    await tab.until("!/fiyat|sunucu/.test(location.hash)");
  });

  it('every tab, by pointer and by keys', async () => {
    await opened(OSS);
    const looks: [string, string][] = [['buyume', 'Büyüdükçe aynı karttan kaç tane gerekir'], ['kartlar', 'Bütün kartları göster'], ['modeller', 'GLM-5'], ['verim', 'Kullanım kaydınız varsa'], ['teknik', 'VLLM_USE_MODELSCOPE=True vllm serve openai-mirror/gpt-oss-120b'], ['neden', 'Önemli olan kişi sayısı değil']];
    for (const [id, part] of looks) {
      await tab.click(`#tab-${id}`);
      await says('#panel', part);
    }
    await tab.run("document.querySelector('#tab-neden').focus()");
    await tab.press('ArrowRight');
    await tab.until("document.activeElement.id === 'tab-buyume' && document.activeElement.getAttribute('aria-selected') === 'true'");
    // A card, and then a model, of the tables.
    await tab.click('#tab-kartlar');
    await tab.run("[...document.querySelectorAll('#panel td button')].find((b) => b.innerText === 'H200').click()");
    await headlineHas('adet H200');
    await tab.click('#tab-modeller');
    await tab.until("[...document.querySelectorAll('#panel td button')].some((b) => b.innerText === 'Qwen3.5-9B') && !document.querySelector('#panel').innerText.includes('okunuyor')");
    await tab.run("[...document.querySelectorAll('#panel td button')].find((b) => b.innerText === 'Qwen3.5-9B').click()");
    await addressHas('model=Qwen/Qwen3.5-9B');
    await says('#headline', 'Qwen3.5-9B');
  });

  it('a record of use is read in the browser, and what it says is used', async () => {
    const file = path.join(home.dir, 'kayit.csv');
    const rows = Array.from({ length: 600 }, (_, i) => `${new Date(Date.UTC(2026, 11, 1, 6) + i * 90_000).toISOString()},u${i % 30},${3000 + ((i * 137) % 5000)},${300 + ((i * 31) % 400)},1000`);
    writeFileSync(file, ['start_time,user,prompt_tokens,completion_tokens,cache_read_tokens', ...rows].join('\n'));
    await opened(OSS);
    await tab.click('#tab-verim');
    await tab.choose('#panel input[type=file]', file);
    await says('.found-box', '600 istek okundu');
    expect(await tab.run("document.querySelector('#recorded').value")).toBe('30');
    await tab.fill('#recorded', '60');
    await tab.click('.found-box button.main');
    await addressHas('istek=');
    expect(await address()).toMatch(/kisi=200&istek=0\.\d+&soru=\d+&tekrar=0\.\d+&cevap=\d+/);
    // One it cannot use says why.
    writeFileSync(file, 'date,prompt_tokens,completion_tokens\n2026-12-01,900000,20000\n2026-12-02,800000,21000\n');
    await tab.choose('#panel input[type=file]', file);
    await says('#panel [role=status]', 'toplamlar');
  });

  it('a measurement of one’s own changes the calculation', async () => {
    await opened(OSS);
    await tab.click('#tab-verim');
    await tab.fill('#printed', 'Successful requests: 64\nMaximum request concurrency: 8\nTotal input tokens: 230400\nTotal generated tokens: 32000\nMedian TPOT (ms): 25.0');
    await tab.run("[...document.querySelectorAll('#panel button')].find((b) => b.innerText === 'Ölçümü oku').click()");
    await says('#panel', 'Token başına 25 ms ölçtünüz');
    await tab.run("[...document.querySelectorAll('#panel button')].find((b) => b.innerText === 'Hesabı buna göre ayarla').click()");
    await addressHas('kat=');
    await tab.click('#tab-neden');
    await says('#panel', 'Kendi ölçümünüz');
  });

  it('another model by its name, a link that shows the same answer, and one that does not exist', async () => {
    await opened(OSS);
    await tab.fill('#words', 'glm');
    await tab.click('#found button');
    await addressHas('model=zai-org/GLM-5');
    await headlineHas('adet B200');
    const [link, said] = [await address(), await headline()];
    await opened(link.slice(1));
    expect(await headline()).toBe(said);
    await opened('model=a/b', '#headline .badge.short');
    expect(await headline()).toBe('Bu model bulunamadı');
    // The browser itself writes down an answer that is not a good one.
    expect(tab.errors.splice(0).every((e) => e.includes('404'))).toBe(true);
  });

  it('when the service cannot read anything it says so, and tries again when asked', async () => {
    down = true;
    await opened(OSS, '#headline .badge.short');
    expect(await headline()).toBe('Veri kaynağına şu an ulaşılamıyor');
    down = false;
    await tab.click('#headline button');
    await headlineHas('yeter');
    expect(tab.errors.splice(0).every((e) => e.includes('503'))).toBe(true);
  });

  it('on a phone nothing is wider than the screen, in the dark too', async () => {
    await tab.as(360, 740, { 'prefers-color-scheme': 'dark' });
    for (const hash of [`${OSS}&secim=kartim&kart=l40s&adet=12`, 'model=zai-org/GLM-5&is=belge&kisi=100000&odeme=kirala', 'model=openai/gpt-oss-120b&is=kod&kisi=40&secim=butce&butce=300000']) {
      await opened(hash);
      await tab.run("document.querySelectorAll('details').forEach((d) => (d.open = true))");
      for (const id of ['neden', 'buyume', 'kartlar', 'modeller', 'verim', 'teknik']) {
        await tab.click(`#tab-${id}`);
        await tab.until(`document.querySelector('#panel').dataset.tab === '${id}'`);
        const { page, wide } = await tab.run<{ page: number; wide: string[] }>(`({ page: document.documentElement.scrollWidth, wide: [...document.querySelectorAll('body *')].filter((e) => e.getBoundingClientRect().right > innerWidth + 1 && !e.closest('.scroll, pre, .tabs, .unseen')).map((e) => e.tagName + '#' + e.id + '.' + e.className).slice(0, 5) })`);
        expect(page, `${hash} ${id}`).toBeLessThanOrEqual(360);
        expect(wide, `${hash} ${id}`).toEqual([]);
      }
    }
    expect(await tab.run("getComputedStyle(document.body).backgroundColor")).toMatch(/^rgb\((\d|[1-5]\d), /);
    await tab.as(1280, 900);
  }, 60_000);

  it('for those who asked for less motion the picture stands still until they start it', async () => {
    await tab.as(1280, 900, { 'prefers-reduced-motion': 'reduce' });
    await opened(OSS);
    expect(await tab.text('#pause')).toBe('Oynat');
    await tab.click('#pause');
    expect(await tab.text('#pause')).toBe('Durdur');
    await tab.as(1280, 900);
  });
});
