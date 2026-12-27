#!/usr/bin/env node
// Usage: node scripts/check-flat.mjs [--update]
// Requires the Vite dev server (default http://localhost:5173/webgpu-shallow-water-sim/)
// and a Chrome/Chromium binary with WebGPU. Override with CHROME_BIN / DEV_URL.
// Runs tests/flat-snapshot.html headlessly, then compares to (or with --update, writes)
// tests/flat-snapshot.json.
import { spawn } from 'node:child_process';
import { existsSync, readFileSync, writeFileSync, mkdtempSync, rmSync, readdirSync } from 'node:fs';
import { homedir, tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { compare } from '../tests/flat-cases.js';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const snapPath = join(root, 'tests', 'flat-snapshot.json');
const update = process.argv.includes('--update');
const base = process.env.DEV_URL || 'http://localhost:5173/webgpu-shallow-water-sim/';

const candidates = [
  process.env.CHROME_BIN,
  '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
].filter(Boolean);
// puppeteer cache fallback
try {
  const d = join(homedir(), '.cache/puppeteer/chrome');
  for (const v of readdirSync(d)) candidates.push(join(d, v, 'chrome-mac-arm64/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing'));
} catch {}
const chrome = candidates.find(existsSync);
if (!chrome) { console.error('No Chrome found; set CHROME_BIN'); process.exit(2); }

const url = base + 'tests/flat-snapshot.html' + (update ? '?mode=generate' : '');
const port = 9300 + Math.floor(Math.random() * 500);
const profile = mkdtempSync(join(tmpdir(), 'flat-chrome-'));
const proc = spawn(chrome, [
  '--headless=new', '--no-sandbox', '--enable-unsafe-webgpu', '--ignore-gpu-blocklist',
  '--user-data-dir=' + profile, '--remote-debugging-port=' + port, 'about:blank',
], { stdio: 'ignore' });
const cleanup = () => { try { proc.kill('SIGKILL'); } catch {} try { rmSync(profile, { recursive: true, force: true }); } catch {} };
process.on('exit', cleanup);
const sleep = ms => new Promise(r => setTimeout(r, ms));

// Minimal CDP client (Node >= 22 has a global WebSocket).
let wsUrl;
for (let k = 0; k < 100 && !wsUrl; k++) {
  try {
    const tabs = await (await fetch(`http://127.0.0.1:${port}/json`)).json();
    wsUrl = tabs.find(t => t.type === 'page')?.webSocketDebuggerUrl;
  } catch {}
  if (!wsUrl) await sleep(200);
}
if (!wsUrl) { console.error('Could not connect to Chrome'); process.exit(2); }
const ws = new WebSocket(wsUrl);
await new Promise(r => ws.addEventListener('open', r));
let nextId = 1; const pending = new Map();
ws.addEventListener('message', e => { const m = JSON.parse(e.data); pending.get(m.id)?.(m); });
const cdp = (method, params = {}) => new Promise(res => { const id = nextId++; pending.set(id, res); ws.send(JSON.stringify({ id, method, params })); });
const evalJs = async expr => (await cdp('Runtime.evaluate', { expression: expr, returnByValue: true })).result?.result?.value;

await cdp('Page.navigate', { url });
let status = '';
for (let k = 0; k < 1200; k++) { // up to ~10 min
  await sleep(500);
  status = (await evalJs("document.getElementById('status')?.textContent")) ?? '';
  if (status.startsWith('DONE')) break;
}
if (!status.startsWith('DONE') || status.includes('ERROR')) {
  console.error('Page did not finish cleanly: ' + status);
  process.exit(2);
}
const run = JSON.parse(await evalJs("document.getElementById('result').textContent"));
ws.close(); cleanup();
if (update) {
  writeFileSync(snapPath, JSON.stringify(run, null, 1) + '\n');
  console.log('Wrote ' + snapPath + ' (gpu: ' + run.meta.gpu + ')');
  process.exit(0);
}
if (!existsSync(snapPath)) { console.error('No snapshot; run with --update'); process.exit(2); }
const snap = JSON.parse(readFileSync(snapPath, 'utf8'));
const cmp = compare(snap, run);
console.log(cmp.lines.join('\n'));
console.log(`\nmax abs diff: ${cmp.maxAbsDiff.toExponential(3)}`);
console.log(cmp.ok ? 'PASS (bit-exact)' : 'FAIL');
process.exit(cmp.ok ? 0 : 1);
