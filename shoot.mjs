// Take the entry's three dashboard screenshots with the downloaded Chrome
// headless shell (Playwright's own download failed twice on this machine).
// Serves /tmp/tr-out over HTTP and captures at 1440x900.
import { chromium } from 'playwright';
import { createServer } from 'node:http';
import { readFileSync, existsSync, statSync } from 'node:fs';
import { join, extname } from 'node:path';

const ROOT = '/tmp/tr-out';
const OUT = '/home/hatch/workspace/makefun/token-radar-01/screenshots';
const MIME = { '.html': 'text/html', '.css': 'text/css', '.js': 'text/javascript', '.json': 'application/json', '.png': 'image/png' };

const server = createServer((req, res) => {
  const p = join(ROOT, decodeURIComponent(req.url.split('?')[0]).replace(/^\/+/, '') || 'dashboard/index.html');
  if (!existsSync(p) || !statSync(p).isFile()) { res.writeHead(404); res.end('not found'); return; }
  res.writeHead(200, { 'content-type': MIME[extname(p)] || 'application/octet-stream' });
  res.end(readFileSync(p));
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));
const port = server.address().port;

const browser = await chromium.launch({
  executablePath: '/home/hatch/workspace/makefun/chrome-headless/chrome-headless-shell-linux64/chrome-headless-shell',
  args: ['--no-sandbox', '--disable-gpu'],
});
const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
page.on('pageerror', (e) => console.error('PAGE ERROR:', e.message));
page.on('console', (m) => { if (m.type() === 'error') console.error('CONSOLE ERROR:', m.text()); });

const shots = [
  ['1-board.png', '/dashboard/index.html#board'],
  ['2-detail.png', '/dashboard/index.html#detail-veda'],
  ['3-filtered.png', '/dashboard/index.html#watchlist'],
];
for (const [name, path] of shots) {
  await page.goto(`http://127.0.0.1:${port}${path}`, { waitUntil: 'networkidle' });
  await page.waitForTimeout(600);
  await page.screenshot({ path: join(OUT, name), type: 'png' });
  console.log(name, 'done');
}
await browser.close();
server.close();
console.log('all screenshots taken');
