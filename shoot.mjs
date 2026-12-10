// Take the entry's three dashboard screenshots with the downloaded Chrome
// headless shell (Playwright's own download failed twice on this machine).
// Serves /tmp/tr-out over HTTP and captures at 1440x900.
// JPEG, not PNG: the dashboard is dense text on flat panels, and PNGs of it
// ran the dossier to 843,093 bytes (radar-4) against radar-3's 764,033.
// JPEG quality 86 keeps the strip text crisp at the judge's viewing size
// (checked side by side with the PNG) and brings the dossier under the
// target. The dossier library and the scorer read JPEG as well as PNG.
// If the capture is ever re-run, these files are the screenshots: do not
// drop PNGs back in alongside them or the dossier doubles up.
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
  ['1-board.jpg', '/dashboard/index.html#board'],
  ['2-detail.jpg', '/dashboard/index.html#detail-veda'],
  ['3-filtered.jpg', '/dashboard/index.html#watchlist'],
];
for (const [name, path] of shots) {
  await page.goto(`http://127.0.0.1:${port}${path}`, { waitUntil: 'networkidle' });
  await page.waitForTimeout(600);
  await page.screenshot({ path: join(OUT, name), type: 'jpeg', quality: 86 });
  console.log(name, 'done');
}
await browser.close();
server.close();
console.log('all screenshots taken');
