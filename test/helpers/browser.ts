/**
 * A Chrome of this computer, driven over its own protocol (chromedevtools.github.io/devtools-protocol): the page is
 * tried in a real browser without another dependency. Where there is none, `chromePath` says so and the tests are left out.
 */
import { spawn } from 'node:child_process';
import { existsSync, rmSync } from 'node:fs';
import { setTimeout as wait } from 'node:timers/promises';
import { tempFolder } from './catalog';

const PLACES = [
  process.env.CHROME_PATH,
  '/usr/bin/google-chrome',
  '/usr/bin/chromium',
  '/usr/bin/chromium-browser',
  '/opt/pw-browsers/chromium',
  '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',
];
export const chromePath = PLACES.find((p) => p && existsSync(p));

/** An answer or an event of the browser. */
interface Message {
  id?: number;
  sessionId?: string;
  method?: string;
  params?: { exceptionDetails?: Thrown; type?: string; args?: { value?: unknown; description?: string }[]; entry?: { level: string; text: string; url?: string } };
  result?: Record<string, unknown>;
  error?: { message: string };
}
interface Thrown {
  text: string;
  exception?: { description?: string; value?: unknown };
}
const told = (t: Thrown) => t.exception?.description ?? `${t.text} ${String(t.exception?.value ?? '')}`;

export interface Tab {
  open(url: string): Promise<void>;
  /** Runs JavaScript in the page and gives its value, awaited when it is a promise. */
  run<T = unknown>(js: string): Promise<T>;
  /** Waits until the JavaScript gives something, and gives that. */
  until<T = unknown>(js: string): Promise<T>;
  /** What an element says, in one line; waits for the element. */
  text(selector: string): Promise<string>;
  click(selector: string): Promise<void>;
  /** Types over what a field holds. */
  fill(selector: string, value: string): Promise<void>;
  /** Presses a key where the focus is. */
  press(key: string): Promise<void>;
  /** Chooses a file in a field for files. */
  choose(selector: string, file: string): Promise<void>;
  /** The size of the window, and what the visitor's system asks for: a light page that moves, where nothing else is said. */
  as(width: number, height: number, asks?: Record<string, string>): Promise<void>;
  /** What went wrong in the page: exceptions, and the errors and warnings of its console. */
  errors: string[];
  close(): Promise<void>;
}

export interface Chrome {
  tab(): Promise<Tab>;
  close(): Promise<void>;
}

/** The longest anything is waited for. */
const PATIENCE_MS = 20_000;

export async function startChrome(): Promise<Chrome> {
  const home = tempFolder('chrome-');
  // No sandbox: containers often do not allow it, and the only page opened is ours.
  const args = ['--headless=new', '--remote-debugging-port=0', `--user-data-dir=${home.dir}`, '--no-first-run', '--no-default-browser-check', '--disable-background-networking', '--disable-component-update', '--no-sandbox', '--lang=tr', 'about:blank'];
  const child = spawn(chromePath as string, args, { stdio: ['ignore', 'ignore', 'pipe'] });
  const gone = new Promise<void>((done) => child.once('exit', () => done()));
  const address = await new Promise<string>((found, failed) => {
    let said = '';
    child.stderr.on('data', (d) => {
      const at = /DevTools listening on (ws:\S+)/.exec((said += String(d)));
      if (at) found(at[1] as string);
    });
    child.once('exit', (code) => failed(new Error(`the browser stopped (${code}): ${said}`)));
    child.once('error', failed);
  });

  const socket = new WebSocket(address);
  await new Promise((open, failed) => {
    socket.addEventListener('open', open, { once: true });
    socket.addEventListener('error', () => failed(new Error('the browser does not answer')), { once: true });
  });
  const waiting = new Map<number, (m: Message) => void>();
  const listeners = new Map<string, (m: Message) => void>();
  socket.addEventListener('message', ({ data }) => {
    const m = JSON.parse(String(data)) as Message;
    if (m.id === undefined) return void listeners.get(m.sessionId ?? '')?.(m);
    waiting.get(m.id)?.(m);
    waiting.delete(m.id);
  });
  let last = 0;
  const send = (method: string, params: object = {}, sessionId?: string): Promise<Record<string, unknown>> =>
    new Promise((done, failed) => {
      const id = ++last;
      waiting.set(id, (m) => (m.error ? failed(new Error(`${method}: ${m.error.message}`)) : done(m.result ?? {})));
      socket.send(JSON.stringify({ id, method, params, ...(sessionId === undefined ? {} : { sessionId }) }));
    });

  async function tab(): Promise<Tab> {
    const { targetId } = await send('Target.createTarget', { url: 'about:blank' });
    const { sessionId } = (await send('Target.attachToTarget', { targetId, flatten: true })) as { sessionId: string };
    const ask = (method: string, params?: object) => send(method, params, sessionId);
    const errors: string[] = [];
    listeners.set(sessionId, ({ method, params }) => {
      if (method === 'Runtime.exceptionThrown') errors.push(told(params?.exceptionDetails as Thrown));
      if (method === 'Runtime.consoleAPICalled' && ['error', 'warning', 'assert'].includes(String(params?.type))) errors.push((params?.args ?? []).map((a) => String(a.value ?? a.description)).join(' '));
      if (method === 'Log.entryAdded' && params?.entry?.level === 'error') errors.push(`${params.entry.text} ${params.entry.url ?? ''}`);
    });
    for (const domain of ['Runtime', 'Log', 'Page', 'DOM']) await ask(`${domain}.enable`);

    const evaluate = async (expression: string, byValue: boolean) => {
      const r = (await ask('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: byValue, userGesture: true })) as { result: { value?: unknown; objectId?: string }; exceptionDetails?: Thrown };
      if (r.exceptionDetails) throw new Error(`${told(r.exceptionDetails)}\n  in ${expression}`);
      return r.result;
    };
    const run = async <T>(js: string) => (await evaluate(js, true)).value as T;
    const until = async <T>(js: string): Promise<T> => {
      const end = Date.now() + PATIENCE_MS;
      for (;;) {
        const value = await run<T>(js);
        if (value) return value;
        if (Date.now() > end) throw new Error(`never came: ${js}${errors.length > 0 ? `\n  the page said: ${errors.join(' | ')}` : ''}`);
        await wait(50);
      }
    };
    const element = (selector: string) => `document.querySelector(${JSON.stringify(selector)})`;
    const there = (selector: string) => until(`!!${element(selector)}`);
    return {
      errors,
      run,
      until,
      async open(url) {
        // Another part of the same page alone would not load it again.
        await ask('Page.navigate', { url: 'about:blank' });
        await ask('Page.navigate', { url });
        await until(`location.href.startsWith(${JSON.stringify(url.split('#')[0])}) && document.readyState === 'complete'`);
      },
      async text(selector) {
        await there(selector);
        return (await run<string>(`${element(selector)}.innerText`)).replace(/\s+/g, ' ').trim();
      },
      async click(selector) {
        await there(selector);
        await run(`${element(selector)}.click()`);
      },
      async fill(selector, value) {
        await there(selector);
        await run(`{ const e = ${element(selector)}; e.focus(); e.value = ${JSON.stringify(value)}; for (const t of ['input', 'change']) e.dispatchEvent(new Event(t, { bubbles: true })); }`);
      },
      async press(key) {
        for (const type of ['keyDown', 'keyUp']) await ask('Input.dispatchKeyEvent', { type, key, code: key });
      },
      async choose(selector, file) {
        await there(selector);
        const { objectId } = await evaluate(element(selector), false);
        await ask('DOM.setFileInputFiles', { files: [file], objectId });
      },
      async as(width, height, asks = {}) {
        await ask('Emulation.setDeviceMetricsOverride', { width, height, deviceScaleFactor: 1, mobile: width < 600 });
        // Never what this machine happens to ask for: Windows servers want less motion.
        const all = { 'prefers-color-scheme': 'light', 'prefers-reduced-motion': 'no-preference', ...asks };
        await ask('Emulation.setEmulatedMedia', { features: Object.entries(all).map(([name, value]) => ({ name, value })) });
      },
      async close() {
        listeners.delete(sessionId);
        await send('Target.closeTarget', { targetId });
      },
    };
  }

  return {
    tab,
    async close() {
      await send('Browser.close').catch(() => undefined);
      await Promise.race([gone, wait(5000).then(() => child.kill('SIGKILL'))]);
      await gone;
      // Its last files may still be held for a moment on Windows.
      rmSync(home.dir, { recursive: true, force: true, maxRetries: 10, retryDelay: 200 });
    },
  };
}
