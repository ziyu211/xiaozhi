/* Browser-level smoke test for the MOBILE LIVE VOICE CALL path.
 *
 * Why this exists: /api/tts returning a WAV does not prove the phone can hear
 * it. The call is VAD -> ASR -> /api/chat/stream -> chunked TTS -> HTMLAudio.
 * On a phone the speaker bleeds into the mic, and barge-in detection can stop
 * the AI's own answer; a non-secure HTTP page cannot even open the mic. Only a
 * real browser can expose these failures.
 *
 * The microphone is replaced with a synthetic AudioContext stream whose level
 * is controllable (window.__setMicLevel), so speaker echo / user speech can be
 * simulated deterministically instead of relying on a physical mic.
 *
 * Run (Windows, after the service is up):
 *   set NODE_PATH=C:\Users\Administrator\node_modules
 *   node tests/browser_call_smoke.cjs
 *
 * Optional env: KB_HTTPS_URL, KB_HTTP_URL, KB_TEST_AUTH, KB_CHROME,
 *               KB_HEADLESS=0, KB_DIAG=1 (verbose diagnostic output only).
 * Exit code is 0 only when every assertion passes.
 */
const { chromium, devices } = require('playwright-core');

const HTTPS_URL = process.env.KB_HTTPS_URL || 'https://192.168.3.213:7861/';
const HTTP_URL = process.env.KB_HTTP_URL || 'http://192.168.3.213:7860/';
const AUTH = process.env.KB_TEST_AUTH || 'kb:change-this-password';
const CHROME = process.env.KB_CHROME ||
  'C:/Users/Administrator/AppData/Local/Google/Chrome/Application/chrome.exe';
const DIAG = process.env.KB_DIAG === '1';

const fails = [];
function expect(name, ok, detail) {
  console.log((ok ? '[PASS] ' : '[FAIL] ') + name + (detail ? ' | ' + detail : ''));
  if (!ok) fails.push(name);
}
function log(tag, obj) { if (DIAG) console.log(tag, JSON.stringify(obj)); }

(async () => {
  const browser = await chromium.launch({
    executablePath: CHROME,
    headless: process.env.KB_HEADLESS !== '0',
    args: [
      '--autoplay-policy=user-gesture-required',
      '--no-sandbox',
      '--mute-audio',
      '--use-fake-ui-for-media-stream',
    ],
  });
  const ctx = await browser.newContext({
    ...devices['Pixel 7'],
    ignoreHTTPSErrors: true,
    extraHTTPHeaders: {
      Authorization: 'Basic ' + Buffer.from(AUTH).toString('base64'),
    },
  });

  // Controllable synthetic microphone; default silence so VAD stays quiet.
  await ctx.addInitScript(() => {
    window.__micLevel = 0;
    if (!navigator.mediaDevices) return;
    navigator.mediaDevices.getUserMedia = async function () {
      const AC = window.AudioContext || window.webkitAudioContext;
      const ac = new AC({ sampleRate: 16000 });
      const osc = ac.createOscillator();
      osc.frequency.value = 220;
      const g = ac.createGain();
      g.gain.value = 0;
      const dst = ac.createMediaStreamDestination();
      osc.connect(g); g.connect(dst); osc.start();
      window.__setMicLevel = (v) => { g.gain.value = v; };
      window.__micAc = ac;
      return dst.stream;
    };
  });

  const errors = [];
  const watch = (p) => {
    p.on('pageerror', (e) => errors.push('pageerror: ' + e.message));
    p.on('console', (m) => {
      if (m.type() === 'error') errors.push('console: ' + m.text());
    });
  };

  // ---------- 1. plain HTTP must explain / redirect instead of going silent ----------
  const httpPage = await ctx.newPage();
  watch(httpPage);
  await httpPage.goto(HTTP_URL, { waitUntil: 'domcontentloaded', timeout: 30000 });
  await httpPage.waitForTimeout(800);
  const httpEnv = await httpPage.evaluate(() => ({
    secure: window.isSecureContext,
    media: !!(navigator.mediaDevices && navigator.mediaDevices.getUserMedia),
    hasCallBtn: !!document.getElementById('callBtn'),
  }));
  log('HTTP_ENV', httpEnv);
  await httpPage.locator('#callBtn').click();
  await httpPage.waitForTimeout(600);
  const httpClick = await httpPage.evaluate(() => {
    const g = document.getElementById('kbSecureGuide');
    return {
      maskOpen: document.getElementById('callMask').classList.contains('open'),
      callCtx: typeof callCtx === 'undefined' ? 'undefined' : !!callCtx,
      toast: (document.getElementById('toast') || {}).textContent || '',
      guide: !!g,
      httpsLink: !!(g && Array.from(g.querySelectorAll('a'))
        .some((a) => /^https:\/\//.test(a.getAttribute('href') || ''))),
      caLink: !!(g && Array.from(g.querySelectorAll('a'))
        .some((a) => /\/cert$/.test(a.getAttribute('href') || ''))),
    };
  });
  log('HTTP_CLICK', httpClick);
  expect('HTTP page is correctly detected as a non-secure context',
    httpEnv.secure === false, JSON.stringify(httpEnv));
  expect('non-secure page shows a persistent HTTPS guide (not a fading toast only)',
    httpClick.guide === true, JSON.stringify(httpClick));
  expect('guide offers a one-tap HTTPS switch and the CA root install link',
    httpClick.httpsLink && httpClick.caLink, JSON.stringify(httpClick));
  await httpPage.close();

  // ---------- 2. HTTPS secure context + call start ----------
  const page = await ctx.newPage();
  watch(page);
  await page.goto(HTTPS_URL, { waitUntil: 'domcontentloaded', timeout: 30000 });
  await page.waitForTimeout(1200);
  const httpsEnv = await page.evaluate(() => ({
    secure: window.isSecureContext,
    media: !!(navigator.mediaDevices && navigator.mediaDevices.getUserMedia),
    version: (document.getElementById('footText') || {}).textContent || '',
  }));
  log('HTTPS_ENV', httpsEnv);
  expect('HTTPS LAN page is a secure context with mediaDevices',
    httpsEnv.secure === true && httpsEnv.media === true, JSON.stringify(httpsEnv));

  await page.evaluate(() => {
    window.__diag = {
      plays: 0, pauses: 0, tts: 0, asr: 0, ended: 0, maxTime: 0,
      playingEvents: 0, timeupdates: 0,
      states: [], toasts: [], playErrors: [], volumes: [],
      playTimes: [], endTimes: [], asrAt: 0, submitAt: 0,
    };
    const P = HTMLMediaElement.prototype;
    const oPlay = P.play, oPause = P.pause;
    P.play = function () {
      const d = window.__diag;
      d.plays++;
      const p = oPlay.apply(this, arguments);
      if (p && p.catch) p.catch((e) => { d.playErrors.push(e.name + ':' + e.message); });
      return p;
    };
    P.pause = function () { window.__diag.pauses++; return oPause.apply(this, arguments); };
    const oFetch = window.fetch;
    window.fetch = function (u) {
      const s = String(u);
      if (s.indexOf('/api/tts') >= 0) window.__diag.tts++;
      if (s.indexOf('/api/asr') >= 0) {
        window.__diag.asr++;
        const p = oFetch.apply(this, arguments);
        p.then(() => { window.__diag.asrAt = performance.now(); }).catch(() => {});
        return p;
      }
      return oFetch.apply(this, arguments);
    };
    document.addEventListener('ended', () => {
      window.__diag.ended++;
      window.__diag.endTimes.push(performance.now());
    }, true);
    document.addEventListener('playing', () => {
      window.__diag.playingEvents++;
      window.__diag.playTimes.push(performance.now());
    }, true);
    document.addEventListener('timeupdate', () => { window.__diag.timeupdates++; }, true);
    const oToast = window.toast;
    if (typeof oToast === 'function') {
      window.toast = function (m) { window.__diag.toasts.push(String(m)); return oToast.apply(this, arguments); };
    }
    window.__diagTimer = setInterval(() => {
      const d = window.__diag;
      try {
        const a = sharedAudio;
        if (a && !a.paused && a.currentTime > d.maxTime) d.maxTime = a.currentTime;
        d.volumes.push(a ? a.volume : -1);
        const s = callCtx ? callCtx.state : '-';
        if (d.states[d.states.length - 1] !== s) d.states.push(s);
      } catch (e) { /* ignore */ }
    }, 80);
  });

  await page.locator('#callBtn').click();
  await page.waitForTimeout(2500);
  const started = await page.evaluate(() => ({
    maskOpen: document.getElementById('callMask').classList.contains('open'),
    hasCtx: typeof callCtx !== 'undefined' && !!callCtx,
    state: (typeof callCtx !== 'undefined' && callCtx) ? callCtx.state : null,
    micLevelSupported: typeof window.__setMicLevel === 'function',
    unlocked: typeof audioUnlocked === 'undefined' ? null : audioUnlocked,
  }));
  log('CALL_STARTED', started);
  expect('call opens on the secure page and starts listening',
    started.maskOpen && started.hasCtx && started.state === 'listen',
    JSON.stringify(started));

  // ---------- 3. drive one complete turn with a synthetic spoken question ----------
  // Use the server TTS to produce a real Chinese utterance, then feed it back
  // as the microphone input: this exercises ASR -> LLM -> TTS -> playback.
  // The question is an exact KB Q&A, so the answer comes via the `done` SSE
  // event (never `delta`) - the path that used to be silent - and is short
  // enough to be spoken as ONE continuous synthesis (no mid-answer gap).
  const turn = await page.evaluate(async () => {
    const q = await fetch('/api/tts', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text: '展馆靠近哪个公园' }),
    });
    const wav = await q.blob();
    const before = { tts: window.__diag.tts, asr: window.__diag.asr };
    const d = window.__diag;
    d.playingEvents = 0; d.timeupdates = 0; d.maxTime = 0; d.ended = 0;
    d.playTimes = []; d.endTimes = []; d.asrAt = 0;
    d.submitAt = performance.now();
    await window.callSubmitWav(wav);
    return {
      wavBytes: wav.size, before,
      after: { tts: window.__diag.tts, asr: window.__diag.asr },
      playingEvents: d.playingEvents, timeupdates: d.timeupdates,
    };
  });
  log('TURN', turn);
  expect('ASR received the injected utterance', turn.after.asr > turn.before.asr,
    JSON.stringify(turn));
  // Regression for the real bug: SSE sends meta/done/final (never delta) for
  // exact Q&A / greetings / deterministic answers, so the answer used to be
  // displayed but never synthesised -> a completely silent call.
  expect('non-delta SSE answer is still synthesised into TTS',
    turn.after.tts - turn.before.tts >= 1, JSON.stringify(turn));
  expect('TTS audio actually starts playing during the call',
    turn.playingEvents >= 1, JSON.stringify(turn));

  const diag = await page.evaluate(() => {
    clearInterval(window.__diagTimer);
    const d = window.__diag;
    const vols = d.volumes.filter((v) => v >= 0);
    // first-sound latency: from utterance submit to the first `playing` event.
    const firstSound = (d.playTimes.length && d.submitAt)
      ? (d.playTimes[0] - d.submitAt) / 1000 : -1;
    // inter-fragment gap: between a fragment's `ended` and the next `playing`.
    let maxGap = -1;
    for (let i = 0; i < d.playTimes.length; i++) {
      const prevEnd = (i > 0 && d.endTimes[i - 1] !== undefined)
        ? d.endTimes[i - 1] : null;
      if (prevEnd !== null) {
        const g = (d.playTimes[i] - prevEnd) / 1000;
        if (g > maxGap) maxGap = g;
      }
    }
    return {
      plays: d.plays, pauses: d.pauses, ended: d.ended, maxTime: d.maxTime,
      playingEvents: d.playingEvents, timeupdates: d.timeupdates,
      tts: d.tts, asr: d.asr, states: d.states, toasts: d.toasts.slice(-12),
      playErrors: d.playErrors, volumeMin: Math.min.apply(null, vols.length ? vols : [-1]),
      fallback: !!document.getElementById('kbAudioFallback'),
      state: typeof callCtx !== 'undefined' && callCtx ? callCtx.state : null,
      turns: typeof callCtx !== 'undefined' && callCtx ? callCtx.turns : -1,
      hasTestBtn: !!document.getElementById('callTestBtn'),
      firstSound: Math.round(firstSound * 100) / 100,
      maxGap: Math.round(maxGap * 100) / 100,
    };
  });
  console.log('CALL_DIAG', JSON.stringify(diag));
  expect('audio actually advanced during the call (not silently blocked)',
    diag.playingEvents >= 1 && diag.maxTime > 0.1,
    'playing=' + diag.playingEvents + ' maxTime=' + diag.maxTime);
  // Naturalness: the old pipeline split short answers into 6-char fragments
  // and synthesised each serially, so on this CPU-bound MeloTTS there was a
  // 6-8 s dead silence between every phrase. The short exact-QA answer must
  // now come out as ONE continuous synthesis with no mid-answer gap.
  expect('short exact-QA answer is spoken as a single continuous synthesis',
    turn.after.tts - turn.before.tts <= 2 && diag.playingEvents >= 1,
    'ttsDelta=' + (turn.after.tts - turn.before.tts) + ' playing=' + diag.playingEvents);
  expect('no long dead silence between answer segments (max gap < 3s)',
    diag.playingEvents >= 2 ? diag.maxGap < 3 : true,
    'maxGap=' + diag.maxGap + 's playingEvents=' + diag.playingEvents);
  log('LATENCY', { firstSound: diag.firstSound, maxGap: diag.maxGap,
    playingEvents: diag.playingEvents });
  expect('shared player volume was never left at zero',
    diag.volumeMin >= 0.99, 'min volume=' + diag.volumeMin);
  expect('no NotAllowedError / play() rejection during the call',
    diag.playErrors.length === 0, JSON.stringify(diag.playErrors));
  expect('call completed a turn and returned to listening',
    diag.turns >= 1 && diag.state === 'listen', 'turns=' + diag.turns + ' state=' + diag.state);
  expect('call panel exposes a one-tap audio self-test',
    diag.hasTestBtn === true, 'hasTestBtn=' + diag.hasTestBtn);
  expect('barge-in did not fire on its own answer',
    !diag.toasts.some((t) => /打断/.test(t)), JSON.stringify(diag.toasts));

  // ---------- 4. echo / barge-in must not eat the answer on a phone ----------
  const echo = await page.evaluate(async () => {
    const c = callCtx, d = window.__diag;
    d.playingEvents = 0; d.maxTime = 0; d.ended = 0;
    // (a) SPEAK while CPU TTS is still synthesising: no audio is rendering,
    // so a loud mic must NOT be interpreted as a user interruption.
    c.state = 'speak'; c.playing = false; c.playStart = 0; c.bargeIn = 0;
    c.speakNoise = 0.006;
    window.__setMicLevel(0.25);
    await new Promise((r) => setTimeout(r, 1600));
    const abortedWhileSilent = c.state !== 'speak';
    // (b) real playback + steady loud speaker echo: the adaptive noise floor
    // and the 1.2 s grace window must keep the answer alive.
    const blob = await fetch('/api/tts', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text: '这是一段用于回声测试的语音' }),
    }).then((r) => r.blob());
    const p = callPlay(blob, c, () => true);
    const err = await Promise.race([
      p, new Promise((r) => setTimeout(() => r('TIMEOUT'), 25000)),
    ]);
    const abortedWhilePlaying = c.state !== 'speak';
    window.__setMicLevel(0);
    c.state = 'listen';
    return {
      abortedWhileSilent, abortedWhilePlaying,
      err: err ? (err.message || String(err)) : null,
      playingEvents: d.playingEvents, maxTime: d.maxTime,
    };
  });
  log('ECHO', echo);
  expect('barge-in ignores loud mic while TTS is still synthesising',
    echo.abortedWhileSilent === false, JSON.stringify(echo));
  expect('steady speaker echo does not cut off the playing answer',
    echo.abortedWhilePlaying === false && echo.err === null &&
    echo.playingEvents >= 1, JSON.stringify(echo));

  expect('no JS runtime errors', errors.length === 0, errors.slice(0, 3).join(' | '));
  await browser.close();
  console.log(fails.length ? 'CALL SMOKE FAILED: ' + fails.join(', ') : 'CALL SMOKE OK');
  process.exit(fails.length ? 1 : 0);
})().catch((e) => { console.error('FATAL', e); process.exit(1); });
