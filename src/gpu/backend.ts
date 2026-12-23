import type { StepParams } from '../sim/lattice';

export interface DrawParams {
  /** 0 smoke, 1 speed, 2 pressure, 3 spin. */
  view: number;
  /** Wind speed, to scale the colours. */
  uIn: number;
  /** Simulation steps since the last draw: how far the smoke has to travel. -1 fills the tunnel with fresh smoke lines. */
  steps: number;
  /** How far the wind has blown since the start, in cells. The smoke pulses with it, so the pulses show the speed. */
  travel: number;
}

/**
 * One way of running the simulation on the graphics chip.
 * WebGPU (compute shaders) and WebGL2 (render-to-texture) both implement it,
 * and both do exactly what src/sim/reference.ts does.
 */
export interface Backend {
  readonly kind: 'webgpu' | 'webgl2';
  /** Short note for the "how it works" panel, e.g. the number format in use. */
  readonly detail: string;
  /** Allocate a grid of w by h cells with still air, and smoke at `dyeScale` times that resolution. */
  resize(w: number, h: number, dyeScale: number): void;
  /** Upload the walls, as made by buildMask. */
  setMask(mask: Uint8Array): void;
  /** Replace all populations: 9 planes of w * h values. */
  setState(g: Float32Array): void;
  /** Read all populations back. Slow; for the self-test. */
  readState(): Promise<Float32Array>;
  /** Advance n time steps. */
  step(n: number, p: StepParams): void;
  /** Move the smoke along and paint the canvas. */
  draw(p: DrawParams): void;
  /**
   * Force on each shape as [fx, fy] pairs, in lattice units.
   * Resolves to null when the previous reading has not come back yet.
   */
  readForces(): Promise<Float32Array | null>;
  /** Called once if the graphics context is lost (e.g. the tab was in the background for long). */
  onLost: (() => void) | null;
  destroy(): void;
}

/** Colour ramps for the views, as a strip of RGBA rows the shaders look up. */
export interface Look {
  /** 256 * 4 bytes per row; rows: smoke tint across the tunnel, speed, pressure, spin. */
  ramps: Uint8Array;
  /** sRGB, 0 to 1. */
  background: [number, number, number];
  solid: [number, number, number];
  rim: [number, number, number];
}

export const RAMP_ROWS = 4;
