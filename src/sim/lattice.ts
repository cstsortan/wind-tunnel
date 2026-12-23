// D2Q9 lattice. Direction 0 is "stay put", 1-4 are the axis neighbours,
// 5-8 the diagonals. y grows downwards, like the screen.
export const CX = [0, 1, 0, -1, 0, 1, -1, -1, 1];
export const CY = [0, 0, 1, 0, -1, 1, 1, -1, -1];
export const WT = [4 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 36, 1 / 36, 1 / 36, 1 / 36];
/** OPP[i] is the direction pointing the opposite way to i. */
export const OPP = [0, 3, 4, 1, 2, 7, 8, 5, 6];

/** How many separate shapes get their own force reading. */
export const MAX_OBJECTS = 16;

/**
 * The nine populations of air with density 1 + d and velocity (ux, uy), each minus its
 * rest weight WT[i]. The whole simulation stores these deviations instead of the populations
 * themselves, which keeps single precision floats accurate at low wind speeds.
 *
 * `a` and `k11` are the shear stress the air carries beyond equilibrium (a is half the
 * difference of the two normal stresses, k11 the shear stress proper); leave them 0 for
 * air in equilibrium. Everything finer than that is set to what equilibrium dictates:
 * this is the cumulant collision with all higher cumulants relaxed fully, which stays
 * stable at viscosities where simpler collisions start to ring.
 *
 * The populations are built from their moments: m20 is the sum of f * cx^2, m21 the sum
 * of f * cx^2 * cy, and so on.
 */
export function populations(out: Float64Array, d: number, ux: number, uy: number, a = 0, k11 = 0): Float64Array {
  const rho = 1 + d;
  const k20 = rho / 3 + a, k02 = rho / 3 - a;
  const m10 = rho * ux, m01 = rho * uy;
  const m20 = d / 3 + a + rho * ux * ux;
  const m02 = d / 3 - a + rho * uy * uy;
  const m11 = k11 + rho * ux * uy;
  const m21 = 2 * ux * k11 + uy * k20 + rho * ux * ux * uy;
  const m12 = 2 * uy * k11 + ux * k02 + rho * ux * uy * uy;
  const m22 = d / 9 + (2 * k11 * k11 - a * a) / rho + ux * ux * k02 + uy * uy * k20 + 4 * ux * uy * k11 + rho * ux * ux * uy * uy;
  out[0] = d - m20 - m02 + m22;
  out[1] = 0.5 * (m10 + m20 - m12 - m22);
  out[2] = 0.5 * (m01 + m02 - m21 - m22);
  out[3] = 0.5 * (-m10 + m20 + m12 - m22);
  out[4] = 0.5 * (-m01 + m02 + m21 - m22);
  out[5] = 0.25 * (m11 + m12 + m21 + m22);
  out[6] = 0.25 * (-m11 - m12 + m21 + m22);
  out[7] = 0.25 * (m11 - m12 - m21 + m22);
  out[8] = 0.25 * (-m11 + m12 - m21 + m22);
  return out;
}

const scratch = new Float64Array(9);
/** One equilibrium population (minus its rest weight). For setting things up; not for hot loops. */
export function equilibriumDev(i: number, d: number, ux: number, uy: number): number {
  return populations(scratch, d, ux, uy)[i];
}

/** What every backend needs to know to advance one time step. */
export interface StepParams {
  /** Wind speed at the inlet and far field, in cells per step. */
  uIn: number;
  /** Relaxation time of the fluid: 3 * viscosity + 0.5. */
  tau0: number;
  /** Smagorinsky term, already multiplied out: 18 * sqrt(2) * Cs^2 (0.5 for Cs = 0.14). */
  smag: number;
  /** Width in cells of the absorbing frame around the tunnel (0 for none). */
  sponge: number;
}

/**
 * Inside the absorbing frame the air is nudged towards the plain oncoming wind, by this
 * fraction per step at the very edge, falling to nothing at the frame's inner side.
 * Without it sound waves and eddies bounce off the edges of the tunnel and come back.
 */
export const SPONGE_PULL = 0.2;

/** Populations are reset to rest when a cell goes outside these bounds (blow-up guard). */
export const RHO_MIN = 0.3;
export const RHO_MAX = 3;
/** Speeds above this (in cells per step) are scaled back; the lattice cannot carry them. */
export const U_MAX = 0.35;
/**
 * Cap on the stress carried by a cell. Real flow stays far below it; together with the
 * bounds above it guarantees every stored number stays finite, whatever gets drawn.
 */
export const PI_MAX = 0.1;
