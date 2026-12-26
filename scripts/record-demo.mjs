// Records the demo as PNG frames plus an ffmpeg concat list. Waiting for the local model is fast-forwarded and
// marked on screen. Env: PW_PATH (playwright package.json), OUT (frames dir), URL (default http://localhost:8000).
import { createRequire } from 'module';
import fs from 'fs';
const require = createRequire(process.env.PW_PATH);
const { chromium } = require('playwright');

const OUT = process.env.OUT;
const URL = process.env.URL ?? 'http://localhost:8000';
fs.mkdirSync(OUT, { recursive: true });
const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: 1280, height: 800 } });
page.on('pageerror', (e) => console.log('PAGEERROR', e.message));
let n = 0;
const list = [];

async function snap(seconds) {
  const file = `f${String(n++).padStart(5, '0')}.png`;
  await page.screenshot({ path: `${OUT}/${file}` });
  list.push({ file, seconds });
}
async function overlay(id, html, css) {
  await page.evaluate(([id, html, css]) => {
    let el = document.getElementById(id);
    if (!el) { el = document.createElement('div'); el.id = id; document.body.appendChild(el); }
    el.setAttribute('style', css);
    el.innerHTML = html;
  }, [id, html, css]);
}
const removeOverlay = (id) => page.evaluate((id) => document.getElementById(id)?.remove(), id);
const CARD = 'position:fixed;inset:0;display:flex;flex-direction:column;align-items:center;justify-content:center;' +
  'background:#0f172a;color:#fff;font:600 40px system-ui;z-index:9999;text-align:center;gap:18px';
const CAPTION = 'position:fixed;left:50%;transform:translateX(-50%);bottom:24px;background:rgba(15,23,42,.92);' +
  'color:#fff;padding:10px 18px;border-radius:10px;font:500 18px system-ui;z-index:9998;max-width:900px;text-align:center';
const BADGE = 'position:fixed;top:64px;right:24px;background:#f59e0b;color:#111;padding:8px 14px;border-radius:999px;' +
  'font:600 15px system-ui;z-index:9998';

async function card(title, subtitle, seconds) {
  await overlay('card', `<div>${title}</div><div style="font:400 22px system-ui;color:#cbd5e1;max-width:950px;line-height:1.5">${subtitle}</div>`, CARD);
  await snap(seconds);
  await removeOverlay('card');
}
async function caption(text, seconds) {
  await overlay('caption', text, CAPTION);
  await snap(seconds);
}

async function ask(question, mode = 'hybrid+rerank') {
  await page.selectOption('#mode', mode);
  for (let i = 1; i <= question.length; i += 2) {
    await page.fill('#q', question.slice(0, i));
    await snap(0.04);
  }
  await page.fill('#q', question);
  await snap(0.4);
  await page.click('#ask');
  const start = Date.now();
  while (await page.locator('#ask').isDisabled()) {
    await overlay('badge', `▶▶ fast-forwarded: local model writing… ${Math.round((Date.now() - start) / 1000)}s`, BADGE);
    await snap(0.12);
    await page.waitForTimeout(1000);
    if (Date.now() - start > 300000) throw new Error('timeout');
  }
  await removeOverlay('badge');
  await page.waitForTimeout(300);
  console.log(`## ${question} (${mode}) -> ${(await page.locator('.answer').innerText()).slice(0, 200)} [${Math.round((Date.now() - start) / 1000)}s]`);
}

await page.goto(URL, { waitUntil: 'networkidle' });
await page.waitForFunction(() => document.getElementById('meta').textContent.includes('passages'), null, { timeout: 120000 });
await card('RAG Policy Assistant',
  'Answers about a fictional company\'s policies, with citations · hybrid search + reranking · all on a laptop', 4);
await snap(1);

await caption('1. A direct question. The answer cites the passage it came from.', 1);
await ask('How much parental leave do adoptive parents get?');
await caption('1. A direct question. The answer cites the passage it came from.', 3);
await caption('Each passage shows how it was found: reranker score, keyword (BM25) rank and embedding rank.', 3.5);

await caption('2. Everyday words instead of the policy terms: meaning-based search still finds the rule.', 1);
await ask('I drove my own car to visit a customer. What do I get back per mile?');
await caption('2. Everyday words instead of the policy terms: meaning-based search still finds the rule.', 2.5);
await page.locator('.answer .cite').first().click();
await page.waitForTimeout(700);
await caption('Click a citation to jump to the passage it refers to.', 3);

await caption('3. Not in the policies: refused in code, because no passage scores high enough. The model is not asked.', 1);
await ask('Can I bring my dog to the office?');
await caption('3. Not in the policies: refused in code, because no passage scores high enough. The model is not asked.', 4);

await caption('4. Same question, keyword search only: the right rule is missed.', 1);
await ask('I left my work laptop on the train. How quickly do I have to tell someone?', 'bm25');
await caption('4. Keyword search only (BM25): the passages do not mention "train" or "laptop left"…', 3.5);
await ask('I left my work laptop on the train. How quickly do I have to tell someone?', 'hybrid+rerank');
await caption('…hybrid search with reranking finds the lost-device rule: report within 1 hour.', 4);
await removeOverlay('caption');

const results = JSON.parse(fs.readFileSync(new globalThis.URL('../eval/results.json', import.meta.url)));
const best = results.retrieval.find((r) => r.strategy === 'section' && r.mode === 'hybrid+rerank');
const bm25 = results.retrieval.find((r) => r.strategy === 'section' && r.mode === 'bm25');
const a = results.answers;
const pct = (x) => `${Math.round(x * 100)}%`;
await card('Measured on 44 questions',
  `Right passage ranked first: ${pct(best['hit@1'])} (keyword search alone: ${pct(bm25['hit@1'])})<br>` +
  `Answers with the right facts: ${pct(a.fact_recall)} · cited the right passage: ${pct(a.cited_correctly)}<br>` +
  `Unanswerable questions refused: ${pct(a.refused_unanswerable)} · model ${a.model}`, 5.5);

const lines = list.flatMap(({ file, seconds }) => [`file '${file}'`, `duration ${seconds}`]);
lines.push(`file '${list[list.length - 1].file}'`);
fs.writeFileSync(`${OUT}/frames.txt`, lines.join('\n') + '\n');
console.log(`${list.length} frames, ${list.reduce((s, f) => s + f.seconds, 0).toFixed(1)}s`);
await browser.close();
