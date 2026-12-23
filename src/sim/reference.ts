import { CX, CY, MAX_OBJECTS, OPP, PI_MAX, RHO_MAX, RHO_MIN, SPONGE_PULL, U_MAX, equilibriumDev, populations } from './lattice';
import type { StepParams } from './lattice';

// Local names: imported bindings are slow to read in hot loops under the test runner.
const cx = CX, cy = CY, opp = OPP;

/**
 * The simulation on the CPU, written for clarity rather than speed.
 * The GPU shaders do exactly this; the tests check the physics here and the
 * self-test page checks both GPU backends against it.
 *
 * State: g[i * n + cell] is population i of a cell after collision, minus its rest weight.
 */
export class ReferenceSim {
  readonly n: number;
  g: Float32Array;
  private next: Float32Array;
  private f = new Float64Array(9);

  constructor(readonly w: number, readonly h: number) {
    this.n = w * h;
    this.g = new Float32Array(9 * this.n);
    this.next = new Float32Array(9 * this.n);
  }

  /** Fill the tunnel with uniform flow. */
  reset(ux = 0, uy = 0): void {
    for (let i = 0; i < 9; i++) this.g.fill(equilibriumDev(i, 0, ux, uy), i * this.n, (i + 1) * this.n);
  }

  /** One time step: pull populations from the neighbours (streaming), then collide. */
  step(mask: Uint8Array, p: StepParams): void {
    const { w, h, n, g, next, f } = this;
    const far = populations(new Float64Array(9), 0, p.uIn, 0); // the plain oncoming wind
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const cell = y * w + x;
        if (mask[cell * 4 + 1] !== 0) {
          for (let i = 0; i < 9; i++) next[i * n + cell] = 0;
          continue;
        }
        const bits = mask[cell * 4];
        f[0] = g[cell];
        for (let i = 1; i < 9; i++) {
          const sx = x - cx[i];
          const sy = y - cy[i];
          if (bits & (1 << (i - 1))) f[i] = g[opp[i] * n + cell]; // bounce back off a wall
          else if (sx < 0 || sy < 0 || sy >= h) f[i] = far[i]; // inlet and far field
          else if (sx >= w) f[i] = g[i * n + cell]; // outlet: nothing changes across it
          else f[i] = g[i * n + sy * w + sx];
        }
        const out = collide(f, far, x, y, w, h, p);
        for (let i = 0; i < 9; i++) next[i * n + cell] = out[i];
      }
    }
    this.g = next;
    this.next = g;
  }

  /** Density deviation and velocity of one cell. */
  macro(cell: number): { d: number; ux: number; uy: number } {
    const { g, n } = this;
    let d = 0, jx = 0, jy = 0;
    for (let i = 0; i < 9; i++) {
      const v = g[i * n + cell];
      d += v;
      jx += cx[i] * v;
      jy += cy[i] * v;
    }
    return { d, ux: jx / (1 + d), uy: jy / (1 + d) };
  }

  /**
   * Force of the air on each shape, by momentum exchange: every population that
   * bounces off a wall hands the wall twice its momentum.
   * Returns [fx, fy] pairs indexed by shape id - 1.
   */
  forces(mask: Uint8Array): Float64Array {
    const { w, h, n, g } = this;
    const out = new Float64Array(MAX_OBJECTS * 2);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const cell = y * w + x;
        const bits = mask[cell * 4];
        if (bits === 0 || mask[cell * 4 + 1] !== 0) continue;
        for (let i = 1; i < 9; i++) {
          // The wall this population hits is the one its opposite would arrive from.
          if (!(bits & (1 << (opp[i] - 1)))) continue;
          const id = mask[((y + cy[i]) * w + x + cx[i]) * 4 + 1];
          if (id === 0 || id > MAX_OBJECTS) continue;
          const v = 2 * g[i * n + cell];
          out[(id - 1) * 2] += cx[i] * v;
          out[(id - 1) * 2 + 1] += cy[i] * v;
        }
      }
    }
    return out;
  }
}

const out9 = new Float64Array(9);

/**
 * Collision: the air in a cell relaxes towards equilibrium. Density and momentum are
 * kept; the shear stress decays at a rate set by the viscosity; everything finer is
 * reset (see `populations`). Where the flow is strained hard the viscosity goes up
 * (Smagorinsky), standing in for the eddies the grid is too coarse to hold.
 *
 * `far` is the plain oncoming wind, which the air is nudged towards near the tunnel's edges.
 */
export function collide(f: ArrayLike<number>, far: ArrayLike<number>, x: number, y: number, w: number, h: number, p: StepParams): Float64Array {
  let d = 0, jx = 0, jy = 0, sxx = 0, syy = 0, sxy = 0;
  for (let i = 0; i < 9; i++) {
    const v = f[i];
    d += v;
    jx += cx[i] * v;
    jy += cy[i] * v;
    sxx += cx[i] * cx[i] * v;
    syy += cy[i] * cy[i] * v;
    sxy += cx[i] * cy[i] * v;
  }
  const rho = 1 + d;
  if (!(rho > RHO_MIN && rho < RHO_MAX)) return out9.fill(0); // blown up: back to rest
  let ux = jx / rho;
  let uy = jy / rho;
  const speed = Math.hypot(ux, uy);
  if (speed > U_MAX) {
    ux *= U_MAX / speed;
    uy *= U_MAX / speed;
  }
  // Shear stress beyond equilibrium: half the difference of the normal stresses, and the shear proper.
  let a = 0.5 * (sxx - syy - rho * (ux * ux - uy * uy));
  let k11 = sxy - rho * ux * uy;
  let stress = Math.sqrt(2 * (a * a + k11 * k11));
  if (stress > PI_MAX) {
    a *= PI_MAX / stress;
    k11 *= PI_MAX / stress;
    stress = PI_MAX;
  }
  const tau = 0.5 * (p.tau0 + Math.sqrt(p.tau0 * p.tau0 + (p.smag * stress) / rho));
  const keep = 1 - 1 / tau;
  populations(out9, d, ux, uy, keep * a, keep * k11);
  // Absorbing frame: strongest at the edge of the tunnel, gone `sponge` cells in.
  const s = Math.max(0, (p.sponge - Math.min(x, y, w - 1 - x, h - 1 - y)) / Math.max(p.sponge, 1));
  const pull = SPONGE_PULL * s * s;
  for (let i = 0; i < 9; i++) out9[i] += pull * (far[i] - out9[i]);
  return out9;
}
