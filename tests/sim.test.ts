import { describe, expect, it } from 'vitest';
import { CX, CY, WT, equilibriumDev } from '../src/sim/lattice';
import type { StepParams } from '../src/sim/lattice';
import { buildMask } from '../src/sim/mask';
import { ReferenceSim } from '../src/sim/reference';

const params = (uIn: number, nu: number, sponge = 12): StepParams => ({ uIn, tau0: 3 * nu + 0.5, smag: 0.5, sponge });

describe('equilibrium', () => {
  it('carries the density, momentum and stress it was built from', () => {
    const d = 0.03, ux = 0.07, uy = -0.04, rho = 1 + d;
    let m = 0, jx = 0, jy = 0, pxx = 0, pxy = 0;
    for (let i = 0; i < 9; i++) {
      const f = equilibriumDev(i, d, ux, uy) + WT[i];
      m += f;
      jx += CX[i] * f;
      jy += CY[i] * f;
      pxx += CX[i] * CX[i] * f;
      pxy += CX[i] * CY[i] * f;
    }
    expect(m).toBeCloseTo(rho, 12);
    expect(jx).toBeCloseTo(rho * ux, 12);
    expect(jy).toBeCloseTo(rho * uy, 12);
    expect(pxx).toBeCloseTo(rho / 3 + rho * ux * ux, 12);
    expect(pxy).toBeCloseTo(rho * ux * uy, 12);
  });
});

describe('a sealed box of air', () => {
  it('keeps its mass while the air sloshes around', () => {
    const w = 40, h = 40;
    const ids = new Uint8Array(w * h);
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++) if (x < 2 || y < 2 || x >= w - 2 || y >= h - 2) ids[y * w + x] = 1;
    const mask = buildMask(ids, w, h);
    const sim = new ReferenceSim(w, h);
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++) {
        const cell = y * w + x;
        if (ids[cell]) continue;
        const ux = 0.08 * Math.sin((2 * Math.PI * y) / h);
        const uy = -0.08 * Math.sin((2 * Math.PI * x) / w);
        for (let i = 0; i < 9; i++) sim.g[i * sim.n + cell] = equilibriumDev(i, 0, ux, uy);
      }
    const mass = () => sim.g.reduce((a, b) => a + b, 0);
    const before = mass();
    let moved = 0;
    for (let s = 0; s < 400; s++) sim.step(mask, params(0, 0.01, 0));
    for (let cell = 0; cell < sim.n; cell++) moved = Math.max(moved, Math.abs(sim.macro(cell).ux));
    expect(Math.abs(mass() - before)).toBeLessThan(1e-4);
    expect(moved).toBeGreaterThan(1e-3); // still flowing, so the check above means something
    expect(moved).toBeLessThan(0.2);
  });
});

describe('an empty tunnel at full wind', () => {
  it('stays smooth: small ripples die out instead of growing', () => {
    // The fastest, thinnest air the wind slider allows. A simpler collision rings here:
    // a ripple three cells long grows until it is a third of the wind speed.
    const w = 120, h = 40, u = 0.11;
    const sim = new ReferenceSim(w, h);
    sim.reset(u, 0);
    for (let k = 0; k < sim.g.length; k++) sim.g[k] += 1e-5 * Math.sin(k * 12.9898);
    const mask = buildMask(new Uint8Array(w * h), w, h);
    for (let s = 0; s < 1500; s++) sim.step(mask, params(u, 0.0009));
    let ripple = 0;
    for (let cell = 0; cell < sim.n; cell++) ripple = Math.max(ripple, Math.abs(sim.macro(cell).uy));
    expect(ripple).toBeLessThan(1e-5);
  });
});

describe('a cylinder in the tunnel', () => {
  it('feels a drag in the textbook ballpark, and no lift', { timeout: 60_000 }, () => {
    // Reynolds number 40: steady flow. The textbook drag coefficient in open air is about 1.5;
    // this tunnel is under 7 diameters tall and the inlet is close, which pushes it to about 2.1.
    const w = 160, h = 80, r = 6, cx = 40, cy = 39.5, u = 0.1;
    const ids = new Uint8Array(w * h);
    let top = h, bottom = 0;
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++)
        if ((x - cx) ** 2 + (y - cy) ** 2 <= r * r) {
          ids[y * w + x] = 1;
          top = Math.min(top, y);
          bottom = Math.max(bottom, y);
        }
    const mask = buildMask(ids, w, h);
    const sim = new ReferenceSim(w, h);
    sim.reset(u, 0);
    const size = bottom - top + 1;
    const p = params(u, (u * size) / 40);
    for (let s = 0; s < 4000; s++) sim.step(mask, p);
    const [fx, fy] = sim.forces(mask);
    const q = 0.5 * u * u * size;
    expect(fx / q).toBeGreaterThan(1.5);
    expect(fx / q).toBeLessThan(2.6);
    expect(Math.abs(fy / q)).toBeLessThan(0.02);
    // Upstream the air still moves at about the wind speed, and nothing has blown up.
    expect(sim.macro(40 * w + 3).ux).toBeCloseTo(u, 2);
    expect(sim.g.every(Number.isFinite)).toBe(true);
  });
});
