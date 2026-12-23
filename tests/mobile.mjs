// Walks every screen of the app at phone sizes in WebKit (Safari's engine), takes a
// screenshot of each, and fails if anything sticks out of the screen, is too small
// to tap, or is too small to read.
//
//   npm run build && npm run preview &
//   node tests/mobile.mjs [base url] [folder for screenshots]
import { mkdirSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { chromium, devices, webkit } from 'playwright';

const base = process.argv[2] ?? 'http://127.0.0.1:4173/';
const out = resolve(process.argv[3] ?? 'mobile-shots');
mkdirSync(out, { recursive: true });

const iphone = devices['iPhone 14'];
const sizes = [
  { name: 'iphone14', engine: webkit, context: iphone },
  { name: '360x780', engine: webkit, context: { ...iphone, viewport: { width: 360, height: 780 } } },
  { name: '430x932', engine: webkit, context: { ...iphone, viewport: { width: 430, height: 932 } } },
  { name: 'landscape-844x390', engine: webkit, context: { ...iphone, viewport: { width: 844, height: 390 } } },
  { name: 'tablet-768x1024', engine: webkit, context: { ...devices['iPad Mini'], viewport: { width: 768, height: 1024 } } },
  { name: 'desktop-1200x630', engine: webkit, context: { viewport: { width: 1200, height: 630 }, deviceScaleFactor: 1 } },
  { name: 'desktop-1440', engine: webkit, context: { viewport: { width: 1440, height: 900 }, deviceScaleFactor: 2 } },
  { name: 'desktop-1440-chromium', engine: chromium, context: { viewport: { width: 1440, height: 900 }, deviceScaleFactor: 1 } },
];

/** Runs in the page: everything that is wrong with the layout right now. */
function inspect() {
  const vw = innerWidth, vh = innerHeight, bad = [];
  const name = (el) => el.tagName.toLowerCase() + (el.id ? '#' + el.id : '') + (el.className && typeof el.className === 'string' ? '.' + el.className.split(' ').join('.') : '');
  if (document.documentElement.scrollWidth !== vw) bad.push(`page is ${document.documentElement.scrollWidth} wide on a ${vw} screen`);
  if (document.documentElement.scrollHeight > vh) bad.push(`page is ${document.documentElement.scrollHeight} tall on a ${vh} screen`);
  for (const el of document.querySelectorAll('body *')) {
    const style = getComputedStyle(el);
    if (style.display === 'none' || style.visibility === 'hidden') continue;
    const rect = el.getBoundingClientRect();
    if (rect.width === 0 || rect.height === 0) continue;
    // The part of it that can be seen: what is left after every box that clips it. (The page itself
    // clips too, but that is exactly what is being checked, so html and body do not count.)
    let l = rect.left, t = rect.top, r = rect.right, b = rect.bottom;
    for (let p = el.parentElement; p && p !== document.body; p = p.parentElement) {
      const ps = getComputedStyle(p);
      if (ps.overflowX === 'visible' && ps.overflowY === 'visible') continue;
      const c = p.getBoundingClientRect();
      l = Math.max(l, c.left), t = Math.max(t, c.top), r = Math.min(r, c.right), b = Math.min(b, c.bottom);
    }
    const seen = r > l && b > t;
    if (seen && (l < -0.5 || t < -0.5 || r > vw + 0.5 || b > vh + 0.5)) bad.push(`${name(el)} sticks out: ${[l, t, r, b].map(Math.round)}`);
    if (!seen) continue;
    if (el.matches('button, input') && (rect.width < 44 || rect.height < 44)) bad.push(`${name(el)} is ${Math.round(rect.width)} by ${Math.round(rect.height)}: too small to tap`);
    const text = [...el.childNodes].some((n) => n.nodeType === 3 && n.textContent.trim());
    if (text && parseFloat(style.fontSize) < 14) bad.push(`${name(el)} text is ${style.fontSize}`);
    if (text && el.scrollWidth > el.clientWidth + 1 && style.overflowX === 'visible' && style.display !== 'inline') bad.push(`${name(el)} text overflows its box`);
  }
  return bad;
}

const failures = [], speeds = [];

for (const size of sizes) {
  const browser = await size.engine.launch(size.engine === chromium ? { args: ['--enable-unsafe-webgpu', '--use-angle=metal'] } : {});
  const errors = [];
  const open = async (query = '', setup) => {
    const context = await browser.newContext(size.context);
    if (setup) await context.addInitScript(setup);
    const page = await context.newPage();
    page.on('pageerror', (e) => errors.push(String(e)));
    page.on('console', (m) => m.type() === 'error' && !m.text().includes('umami') && errors.push(m.text()));
    await page.goto(base + query);
    return page;
  };
  const check = async (page, screen) => {
    await page.screenshot({ path: join(out, `${size.name}-${screen}.png`) });
    const bad = await page.evaluate(inspect);
    for (const b of bad) failures.push(`${size.name} / ${screen}: ${b}`);
    console.log(`${bad.length ? 'FAIL' : 'ok  '} ${size.name} / ${screen}`);
  };
  const set = (page, id, value) => page.evaluate(([id, value]) => {
    const el = document.getElementById(id);
    el.value = value;
    el.dispatchEvent(new Event('input', { bubbles: true }));
  }, [id, String(value)]);
  const speed = async (page, path) => {
    await page.click('#about-open');
    speeds.push(`${size.name} (${path}): ${await page.textContent('#stats')}`);
    await page.click('#about button');
  };

  let page = await open();
  await page.waitForTimeout(2500);
  await check(page, '01-first-screen');
  await page.waitForTimeout(5000);
  await check(page, '02-flowing');
  for (const [k, view] of ['Speed', 'Pressure', 'Spin'].entries()) {
    await page.click(`.views button:has-text("${view}")`);
    await page.waitForTimeout(400);
    await check(page, `0${3 + k}-view-${view.toLowerCase()}`);
  }
  await page.click('.views button:has-text("Smoke")');
  for (const [k, shape] of ['Wing', 'Cyclist', 'Bridge', 'Duel'].entries()) {
    await page.click(`#shapes button:has-text("${shape}")`);
    await page.waitForTimeout(3500);
    await check(page, `0${6 + k}-shape-${shape.toLowerCase()}`);
  }
  await page.click('#shapes button:has-text("Wing")');
  await set(page, 'tilt-range', 22);
  await page.waitForTimeout(3500);
  await check(page, '10-wing-tilted');
  await set(page, 'wind', 100);
  await page.waitForTimeout(3000);
  await check(page, '11-full-wind');
  await set(page, 'wind', 0);
  await page.waitForTimeout(1500);
  await check(page, '12-no-wind');
  await set(page, 'wind', 55);

  // Draw a shape, rub a gap in it, drag it to the corner.
  await page.click('#clear');
  await page.waitForTimeout(600);
  await check(page, '13-cleared');
  const stage = await page.locator('#stage').boundingBox();
  const at = (fx, fy) => [stage.x + fx * stage.width, stage.y + fy * stage.height];
  const drag = async (points) => {
    await page.mouse.move(...at(...points[0]));
    await page.mouse.down();
    for (const p of points.slice(1)) await page.mouse.move(...at(...p), { steps: 8 });
    await page.mouse.up();
  };
  await drag([[0.3, 0.4], [0.3, 0.6], [0.55, 0.6], [0.55, 0.4], [0.3, 0.4]]);
  await page.waitForTimeout(2500);
  await check(page, '14-drawn');
  await page.click('button:has-text("Erase")');
  await drag([[0.42, 0.3], [0.42, 0.7]]);
  await page.waitForTimeout(1500);
  await check(page, '15-erased');
  await page.click('button:has-text("Move")');
  await drag([[0.33, 0.5], [0.02, 0.02]]);
  await page.waitForTimeout(1500);
  await check(page, '16-moved-to-corner');

  await page.click('#about-open');
  await page.waitForTimeout(400);
  await check(page, '17-how-it-works');
  await page.evaluate(() => document.querySelector('#about article').scrollTo(0, 1e6));
  await page.waitForTimeout(300);
  await check(page, '18-how-it-works-end');
  await page.click('#about button');
  await speed(page, 'default path');
  await page.context().close();

  // The fallback path, and no graphics at all.
  page = await open('?gl');
  await page.waitForTimeout(6000);
  await check(page, '19-webgl2-path');
  await speed(page, 'WebGL2 path');
  await page.context().close();

  page = await open('', () => {
    Object.defineProperty(navigator, 'gpu', { value: undefined });
    const real = HTMLCanvasElement.prototype.getContext;
    HTMLCanvasElement.prototype.getContext = function (type, ...rest) {
      return type === '2d' ? real.call(this, type, ...rest) : null;
    };
  });
  await page.waitForTimeout(1000);
  if (await page.isHidden('#notice')) failures.push(`${size.name}: no notice when the browser cannot run the tunnel`);
  await check(page, '20-cannot-run-notice');
  await page.context().close();

  for (const e of errors.filter((e) => !e.includes('needs WebGPU') && !e.includes('WebGL2'))) failures.push(`${size.name}: ${e}`);
  await browser.close();
}

console.log('\n' + speeds.join('\n'));
writeFileSync(join(out, 'report.txt'), [`${failures.length} problems`, ...failures, '', ...speeds].join('\n') + '\n');
if (failures.length) {
  console.error(`\n${failures.length} problems:\n` + failures.join('\n'));
  process.exit(1);
}
console.log('\nNothing sticks out, everything can be tapped and read.');
