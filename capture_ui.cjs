const { chromium } = require('playwright-core');

(async () => {
    const exe = 'C:/Users/Administrator/AppData/Local/Google/Chrome/Application/chrome.exe';
    const browser = await chromium.launch({ executablePath: exe, headless: true, args: ['--no-sandbox'] });
    const page = await browser.newPage({ viewport: { width: 1100, height: 680 } });
    const errors = [];
    page.on('pageerror', e => errors.push('pageerror: ' + e.message));
    page.on('console', m => { if (m.type() === 'error') errors.push('console: ' + m.text()); });
    const shot = async n => {
        await page.evaluate(() => { const t = document.getElementById('toast'); if (t) t.classList.remove('show'); });
        await page.waitForTimeout(280);
        await page.screenshot({ path: 'D:/data/llama_kb/data/' + n });
    };
    const ask = async (text, file) => {
        await page.evaluate(() => { newChat(); });
        await page.locator('#q').fill(text);
        await page.locator('#sendBtn').click();
        await page.waitForFunction(() => !document.getElementById('pending'), null, { timeout: 90000 });
        await page.waitForTimeout(350);
        if (file) await shot(file);
        return {
            cid: await page.evaluate(() => currentConv),
            answer: (await page.locator('.msg.ai .bubble').last().innerText()).replace(/\n/g, ' '),
            meta: (await page.locator('.msg.ai .meta').last().innerText()).replace(/\n/g, ' '),
            refs: await page.locator('.ref-toggle').last().count(),
            note: await page.locator('.answer-note').last().count()
                ? (await page.locator('.answer-note').last().innerText()).replace(/\n/g, ' ') : ''
        };
    };

    await page.goto('http://127.0.0.1:7860', { waitUntil: 'domcontentloaded' });
    await page.waitForTimeout(1500);
    await page.evaluate(() => { newChat(); });
    await page.waitForTimeout(300);
    await shot('ui-kb-empty.png');
    const chip = await page.locator('#kbSelect').innerText();
    const strip = await page.locator('#kbStrip').innerText();
    const nav = await page.locator('.nav-item').allInnerTexts();
    const groups = await page.locator('.group').allInnerTexts();
    const headline = await page.locator('#emptyState h1').innerText();
    const quick = await page.locator('.quick button').allInnerTexts();

    await page.evaluate(() => go('collections'));
    await page.waitForTimeout(500);
    await shot('ui-kb-bases.png');
    const cards = await page.locator('.kb-card').count();
    const flow0 = await page.locator('#flowHint').innerText();

    await page.evaluate(() => setActiveCollection(2));
    await page.waitForTimeout(500);
    await page.evaluate(() => go('docs'));
    await page.waitForTimeout(500);
    await shot('ui-kb-docs.png');
    const docRows = await page.locator('#docTable tr').count();
    const jobs = await page.locator('.job').count();
    const scope = await page.locator('#ingestScope').innerText();

    await page.evaluate(() => go('search'));
    await page.locator('#sQuery').fill('KV cache 有哪些实现');
    await page.locator('#sMin').fill('0.2');
    await page.locator('#sBtn').click();
    await page.waitForTimeout(2500);
    await shot('ui-kb-search.png');
    const sCount = await page.locator('#sCount').innerText();
    const sHits = await page.locator('#sHits .hit').count();

    if (sHits) {
        await page.locator('#sHits .ctx-btn').first().click();
        await page.waitForTimeout(500);
        await shot('ui-kb-context.png');
        console.log('CONTEXT MODAL  :', await page.locator('#ctxMask').evaluate(e => e.classList.contains('open')),
            '| parts', await page.locator('.ctx-part').count());
        await page.locator('#ctxClose').click();
    }

    // The exact failure the user reported: a plain greeting used to render three
    // empty "[n] 来源：sample.txt" lines. It must now show readable Chinese.
    const greeting = await ask('hello', 'ui-kb-greeting.png');
    const technical = await ask('GGUF 文件头里有哪些字段？', 'ui-kb-answer.png');

    await page.evaluate(() => reindexKb(2));
    await page.waitForTimeout(1800);
    await page.evaluate(() => go('collections'));
    await page.waitForTimeout(700);
    await shot('ui-kb-flow.png');
    const flow1 = await page.locator('#flowHint').innerText();
    const doneSteps = await page.locator('.flow-step.done').count();

    await page.evaluate(() => go('endpoints'));
    await page.waitForTimeout(500);
    await shot('ui-kb-endpoints.png');

    await page.locator('#settingsBtn').click();
    await page.waitForTimeout(350);
    await shot('ui-kb-settings.png');
    const settings = await page.locator('#settingsBody').innerText();
    await page.locator('#settingsBtn').click();

    console.log('HEADLINE       :', headline, '| quick:', quick.map(s => s.trim()).join(' / '));
    console.log('NAV ITEMS      :', nav.map(s => s.trim()).join(' / '));
    console.log('GROUPS         :', groups.map(s => s.trim()).join(' / '));
    console.log('KB SELECT      :', chip.replace(/\n/g, ' '), '| strip:', strip.replace(/\n/g, ' '));
    console.log('KB CARDS       :', cards, '| flow:', flow0, '->', flow1, '| done steps', doneSteps);
    console.log('DOCS           :', docRows, 'rows |', jobs, 'jobs | scope:', scope.replace(/\n/g, ' '));
    console.log('SEARCH         :', sCount, '| hits', sHits);
    console.log('GREETING REPLY :', greeting.meta, '|', greeting.answer.slice(0, 100), '| note:', greeting.note);
    console.log('TECHNICAL REPLY:', technical.meta, '|', technical.answer.slice(0, 120), '| refs:', technical.refs);
    console.log('SETTINGS       :', settings.replace(/\n/g, ' ').slice(0, 160));
    console.log('JS ERRORS      :', errors.length ? errors.join(' || ') : 'none');

    // Only remove the conversations this verification created; leave user data alone.
    await page.evaluate(async ids => {
        for (const id of ids) await fetch('/api/conversations?id=' + id, { method: 'DELETE' });
        await loadConversations();
    }, [greeting.cid, technical.cid].filter(Boolean));

    if (!greeting.answer || greeting.answer.includes('来源：sample.txt'))
        throw new Error('greeting reply is still broken: ' + greeting.answer);
    if (!technical.answer || technical.answer.includes('来源：sample.txt'))
        throw new Error('technical reply is still broken: ' + technical.answer);
    if (errors.length) throw new Error('browser JS errors: ' + errors.join(' || '));
    await browser.close();
})().catch(e => { console.error('CAPTURE FAILED:', e.stack); process.exit(1); });
