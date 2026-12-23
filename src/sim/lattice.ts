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
 * Equilibrium population minus its rest weight, for density 1 + d and velocity (ux, uy).
 * The whole simulation stores these deviations instead of the populations themselves,
 * which keeps single precision floats accurate at low wind speeds.
 */
export function equilibriumDev(i: number, d: number, ux: number, uy: number): number {
  const cu = CX[i] * ux + CY[i] * uy;
  return WT[i] * (d + (1 + d) * (3 * cu + 4.5 * cu * cu - 1.5 * (ux * ux + uy * uy)));
}

/** What every backend needs to know to advance one time step. */
export interface StepParams {
  /** Wind speed at the inlet and far field, in cells per step. */
  uIn: number;
  /** Relaxation time of the fluid: 3 * viscosity + 0.5. */
  tau0: number;
  /** Smagorinsky term, already multiplied out: 18 * sqrt(2) * Cs^2. */
  smag: number;
  /** Width in cells of the damping zone in front of the outlet. */
  sponge: number;
}

/** Extra viscosity inside the sponge zone, 0 before it, rising to SPONGE_NU at the outlet. */
export const SPONGE_NU = 0.08;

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
