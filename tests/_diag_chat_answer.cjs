/* Diagnostic: text-chat path. Type a question, send, read the rendered answer. */
const { chromium, devices } = require('playwright-core');
const HTTPS_URL = process.env.KB_HTTPS_URL || 'https://192.168.3.213:7861/';
const AUTH = process.env.KB_TEST_AUTH || 'kb:change-this-password';
const CHROME = process.env.KB_CHROME ||
  'C:/Users/Administrator/AppData/Local/Google/Chrome/Application/chrome.exe';
const QUESTION = process.env.KB_Q || '展馆靠近哪个公园';

(async () => {
  const browser = await chromium.launch({ executablePath: CHROME, headless: true,
    args: ['--no-sandbox','--mute-audio','--use-fake-ui-for-media-stream'] });
  const ctx = await browser.newContext({ ...devices['Pixel 7'], ignoreHTTPSErrors: true,
    extraHTTPHeaders: { Authorization: 'Basic ' + Buffer.from(AUTH).toString('base64') } });
  const page = await ctx.newPage();
  page.on('pageerror', (e) => console.log('PAGEERR', e.message));
  await page.goto(HTTPS_URL, { waitUntil: 'domcontentloaded', timeout: 30000 });
  await page.waitForTimeout(1200);
  // find the chat input and send button
  const hasInput = await page.evaluate(() => {
    const inp = document.querySelector('#msgInput') || document.querySelector('textarea') ||
      document.querySelector('input[type=text]');
    return inp ? (inp.id || inp.className || inp.tagName) : null;
  });
  console.log('INPUT', hasInput);
  const r = await page.evaluate(async (q) => {
    const inp = document.querySelector('#q') || document.querySelector('#msgInput') ||
      document.querySelector('textarea') || document.querySelector('input[type=text]');
    if (!inp) return { err: 'no input' };
    // #q is a <textarea>; use the right prototype's value setter so the React/Vue
    // controlled input actually picks up the change.
    const proto = inp.tagName === 'TEXTAREA' ? window.HTMLTextAreaElement.prototype
                                             : window.HTMLInputElement.prototype;
    const setter = Object.getOwnPropertyDescriptor(proto, 'value').set;
    if (setter) setter.call(inp, q); else inp.value = q;
    inp.dispatchEvent(new Event('input', { bubbles: true }));
    const btn = document.querySelector('#sendBtn') || document.querySelector('button.send') ||
      document.querySelector('.send-btn');
    if (btn) btn.click();
    // wait for an assistant bubble
    for (let i=0;i<80;i++){
      const bubbles = Array.from(document.querySelectorAll('.msg, .bubble, [class*=msg]'));
      const last = bubbles[bubbles.length-1];
      if (last && !/…|…$/.test(last.textContent)) {
        await new Promise(r=>setTimeout(r,300));
        return { sent: q, bubbles: bubbles.map(b=>b.textContent.trim()).slice(-4) };
      }
      await new Promise(r=>setTimeout(r,300));
    }
    return { sent: q, bubbles: Array.from(document.querySelectorAll('.msg, .bubble, [class*=msg]')).map(b=>b.textContent.trim()).slice(-4) };
  }, QUESTION);
  console.log('CHAT_RESULT', JSON.stringify(r).slice(0,700));
  await browser.close();
})().catch(e => { console.error('FATAL', e); process.exit(1); });
