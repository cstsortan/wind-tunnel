// Developer page (npm run dev, then open /selftest.html): runs the same small
// flow on the CPU reference and on each GPU backend and reports how far apart they end up.
import type { Backend } from './gpu/backend';
import { createWebGL2 } from './gpu/webgl2';
import { createWebGPU } from './gpu/webgpu';
import { makeLook } from './look';
import { equilibriumDev } from './sim/lattice';
import type { StepParams } from './sim/lattice';
import { buildMask } from './sim/mask';
import { ReferenceSim } from './sim/reference';

const w = 96, h = 64, steps = 120;
const p: StepParams = { uIn: 0.08, tau0: 0.53, smag: 0.5, sponge: 12 };

const ids = new Uint8Array(w * h);
for (let y = 0; y < h; y++)
  for (let x = 0; x < w; x++) {
    if ((x - 30) ** 2 + (y - 26) ** 2 < 49) ids[y * w + x] = 1; // a disc
    if (x > 52 && x < 60 && y > 36 && y < 52) ids[y * w + x] = 2; // a block
    if (x > 70 && y === 0) ids[y * w + x] = 3; // something touching the edge
  }
const mask = buildMask(ids, w, h);

const start = new Float32Array(9 * w * h);
for (let y = 0; y < h; y++)
  for (let x = 0; x < w; x++) {
    const ux = 0.06 + 0.03 * Math.sin((2 * Math.PI * y) / h), uy = 0.03 * Math.sin((4 * Math.PI * x) / w);
    for (let i = 0; i < 9; i++) start[i * w * h + y * w + x] = ids[y * w + x] ? 0 : equilibriumDev(i, 0.01 * Math.cos(x / 9), ux, uy);
  }

const reference = new ReferenceSim(w, h);
reference.g.set(start);
for (let s = 0; s < steps; s++) reference.step(mask, p);
const expectForces = reference.forces(mask);

async function check(name: string, make: (canvas: HTMLCanvasElement) => Promise<Backend | null> | Backend) {
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = 64;
  try {
    const backend = await make(canvas);
    if (!backend) return { name, available: false };
    backend.resize(w, h, 2);
    backend.setMask(mask);
    backend.setState(start);
    backend.step(steps, p);
    const got = await backend.readState();
    let worst = 0, scale = 0;
    for (let k = 0; k < got.length; k++) {
      worst = Math.max(worst, Math.abs(got[k] - reference.g[k]));
      scale = Math.max(scale, Math.abs(reference.g[k]));
    }
    const forces = await backend.readForces();
    let forceError = 0;
    for (let k = 0; k < 6; k++) forceError = Math.max(forceError, Math.abs(forces![k] - expectForces[k]));
    backend.draw({ view: 0, uIn: p.uIn, steps: 1, travel: 0 });
    const result = { name, available: true, detail: backend.detail, worst, scale, forceError, force: Array.from(expectForces.slice(0, 6)), pass: worst < 2e-5 && forceError < 2e-4 };
    backend.destroy();
    return result;
  } catch (error) {
    return { name, available: true, pass: false, error: String(error) };
  }
}

const look = makeLook();
const results = [await check('webgl2', (c) => createWebGL2(c, look)), await check('webgpu', (c) => createWebGPU(c, look))];
document.getElementById('out')!.textContent = JSON.stringify(results, null, 2);
(window as unknown as { selftest: unknown }).selftest = results;
