/* Browser-level smoke test for mobile TTS playback (v2.5.9+).
 *
 * Why this exists: HTTP tests can verify the WAV bytes, but only a real
 * browser can prove that HTMLMediaElement.play() is permitted. iOS Safari and
 * mobile WebViews block play() outside a user gesture; TTS synthesis is async,
 * so a fresh `new Audio(blobURL)` afterwards stays silent with no error.
 * The Web UI fixes this with one shared element unlocked on first gesture +
 * a visible <audio controls> fallback when play() is refused.
 *
 * Run (Windows, after the service is up):
 *   set NODE_PATH=C:\Users\Administrator\node_modules
 *   node tests/browser_audio_smoke.cjs
 *
 * Optional env: KB_BASE_URL, KB_TEST_AUTH (user:pass), KB_CHROME,
 *               KB_HEADLESS=0. Requires playwright-core + a local Chrome.
 * Exit code is 0 only when every assertion passes.
 */
const { chromium } = require('playwright-core');

const BASE = process.env.KB_BASE_URL || 'http://127.0.0.1:7860/';
const AUTH = process.env.KB_TEST_AUTH || 'kb:change-this-password';
const CHROME = process.env.KB_CHROME ||
  'C:/Users/Administrator/AppData/Local/Google/Chrome/Application/chrome.exe';

(async () => {
  const browser = await chromium.launch({
    executablePath: CHROME,
    headless: process.env.KB_HEADLESS !== '0',
    args: ['--autoplay-policy=user-gesture-required', '--no-sandbox', '--mute-audio'],
  });
  const ctx = await browser.newContext({
    extraHTTPHeaders: {
      Authorization: 'Basic ' + Buffer.from(AUTH).toString('base64'),
    },
  });
  const errors = [];
  const watch = (p) => {
    p.on('pageerror', (e) => errors.push('pageerror: ' + e.message));
    p.on('console', (m) => { if (m.type() === 'error') errors.push('console: ' + m.text()); });
  };
  const fails = [];
  const expect = (name, ok, detail) => {
    console.log((ok ? '[PASS] ' : '[FAIL] ') + name + (detail ? ' | ' + detail : ''));
    if (!ok) fails.push(name);
  };

  const page = await ctx.newPage();
  watch(page);
  await page.goto(BASE, { waitUntil: 'domcontentloaded', timeout: 30000 });
  await page.waitForTimeout(1000);

  const defs = await page.evaluate(() => ({
    getAudioEl: typeof getAudioEl,
    unlockAudio: typeof unlockAudio,
    playAudioBlob: typeof playAudioBlob,
    showAudioFallback: typeof showAudioFallback,
    unlocked: typeof audioUnlocked === 'undefined' ? null : audioUnlocked,
  }));
  console.log('DEFS', JSON.stringify(defs));
  expect('shared-player API present',
    ['getAudioEl', 'unlockAudio', 'playAudioBlob', 'showAudioFallback']
      .every((k) => defs[k] === 'function'), JSON.stringify(defs));
  expect('not unlocked before any gesture', defs.unlocked === false,
    'unlocked=' + defs.unlocked);

  await page.mouse.click(400, 300);           // CDP trusted user gesture
  await page.waitForTimeout(400);
  const gesture = await page.evaluate(() => ({
    unlocked: typeof audioUnlocked === 'undefined' ? null : audioUnlocked,
    inDom: typeof sharedAudio === 'undefined' ? null : !!(sharedAudio && sharedAudio.parentNode),
  }));
  console.log('AFTER_GESTURE', JSON.stringify(gesture));
  expect('first gesture unlocks the shared element',
    gesture.unlocked === true && gesture.inDom === true, JSON.stringify(gesture));

  const play = await page.evaluate(async () => {
    const r = await fetch('/api/tts', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text: '浏览器播放测试' }),
    });
    const blob = await r.blob();
    const err = await Promise.race([
      playAudioBlob(blob, {}),
      new Promise((res) => setTimeout(() => res('TIMEOUT'), 9000)),
    ]);
    return { http: r.status, bytes: blob.size, error: err ? (err.message || String(err)) : null };
  });
  console.log('PLAY_WITH_GESTURE', JSON.stringify(play));
  expect('TTS WAV plays after gesture', play.http === 200 && play.error === null,
    JSON.stringify(play));

  // Deterministic blocked path: force NotAllowedError, then check both the
  // visible fallback and that playAudioBlob resolves (call loop must not hang).
  const forced = await page.evaluate(async () => {
    const orig = HTMLMediaElement.prototype.play;
    HTMLMediaElement.prototype.play = function () {
      const e = new Error('play() blocked by autoplay policy');
      e.name = 'NotAllowedError';
      return Promise.reject(e);
    };
    const blob = new Blob([new Uint8Array([82, 73, 70, 70])], { type: 'audio/wav' });
    let err;
    try {
      err = await Promise.race([
        playAudioBlob(blob, {}),
        new Promise((res) => setTimeout(() => res('TIMEOUT'), 5000)),
      ]);
    } finally {
      HTMLMediaElement.prototype.play = orig;
    }
    const box = document.getElementById('kbAudioFallback');
    return {
      resolved: err !== 'TIMEOUT',
      message: err && err.message ? err.message : null,
      fallback: !!box,
      controls: !!(box && box.querySelector('audio[controls]')),
    };
  });
  console.log('FORCED_BLOCK', JSON.stringify(forced));
  expect('blocked play shows visible <audio controls> fallback',
    forced.resolved && forced.fallback && forced.controls, JSON.stringify(forced));
  expect('blocked play gives a Chinese hint',
    !!forced.message && /点一下屏幕|播放条/.test(forced.message), String(forced.message));

  console.log('JS_ERRORS', JSON.stringify(errors.slice(0, 8)));
  expect('no JS runtime errors', errors.length === 0, errors.slice(0, 3).join(' | '));

  await browser.close();
  console.log(fails.length ? 'SMOKE FAILED: ' + fails.join(', ') : 'SMOKE OK');
  process.exit(fails.length ? 1 : 0);
})().catch((e) => { console.error('FATAL', e); process.exit(1); });
