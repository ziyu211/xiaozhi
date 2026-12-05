/* Diagnostic: run one real call turn and CAPTURE the answer text.
   Injects a spoken question, then reads the 'ai' log line. */
const { chromium, devices } = require('playwright-core');
const HTTPS_URL = process.env.KB_HTTPS_URL || 'https://192.168.3.213:7861/';
const AUTH = process.env.KB_TEST_AUTH || 'kb:change-this-password';
const CHROME = process.env.KB_CHROME ||
  'C:/Users/Administrator/AppData/Local/Google/Chrome/Application/chrome.exe';
const QUESTION = process.env.KB_Q || '展馆靠近哪个公园';

(async () => {
  const browser = await chromium.launch({
    executablePath: CHROME, headless: true,
    args: ['--autoplay-policy=user-gesture-required','--no-sandbox','--mute-audio','--use-fake-ui-for-media-stream'],
  });
  const ctx = await browser.newContext({ ...devices['Pixel 7'], ignoreHTTPSErrors: true,
    extraHTTPHeaders: { Authorization: 'Basic ' + Buffer.from(AUTH).toString('base64') } });
  await ctx.addInitScript(() => {
    window.__micLevel = 0;
    if (!navigator.mediaDevices) return;
    navigator.mediaDevices.getUserMedia = async function () {
      const AC = window.AudioContext || window.webkitAudioContext;
      const ac = new AC({ sampleRate: 16000 });
      const osc = ac.createOscillator(); osc.frequency.value = 220;
      const g = ac.createGain(); g.gain.value = 0;
      const dst = ac.createMediaStreamDestination();
      osc.connect(g); g.connect(dst); osc.start();
      window.__setMicLevel = (v) => { g.gain.value = v; };
      return dst.stream;
    };
  });
  const page = await ctx.newPage();
  page.on('pageerror', (e) => console.log('PAGEERR', e.message));
  await page.goto(HTTPS_URL, { waitUntil: 'domcontentloaded', timeout: 30000 });
  await page.waitForTimeout(1200);
  await page.locator('#callBtn').click();
  await page.waitForTimeout(2500);
  const turn = await page.evaluate(async (q) => {
    const wav = await fetch('/api/tts', { method:'POST',
      headers:{'Content-Type':'application/json'}, body:JSON.stringify({text:q}) }).then(r=>r.blob());
    const logBefore = document.getElementById('callLog').textContent;
    await window.callSubmitWav(wav);
    // wait for the turn to finish (back to listen)
    for (let i=0;i<120;i++){
      if (typeof callCtx!=='undefined' && callCtx && callCtx.state==='listen' && callCtx.turns>=1) break;
      await new Promise(r=>setTimeout(r,250));
    }
    return {
      q,
      log: document.getElementById('callLog').textContent,
      turns: (typeof callCtx!=='undefined'&&callCtx)?callCtx.turns:-1,
      state: (typeof callCtx!=='undefined'&&callCtx)?callCtx.state:null,
    };
  }, QUESTION);
  console.log('ANSWER_LOG', JSON.stringify(turn.log).slice(0, 600));
  console.log('TURNS', turn.turns, 'STATE', turn.state);
  await browser.close();
})().catch(e => { console.error('FATAL', e); process.exit(1); });
