import { fillPolygon, stampCapsule } from './raster';
import type { Grid } from './raster';

// Ready-made shapes. Each is described in its own units with y pointing up,
// nose into the wind (wind blows left to right), then scaled to fit the tunnel.

type Part =
  | { poly: number[] } // flat x, y list
  | { line: [number, number, number, number]; r: number } // thick line; a zero-length line is a disc
  | { ring: [number, number, number]; r: number }; // circle outline: cx, cy, radius; r is half the thickness

export type PresetId = 'car' | 'wing' | 'cyclist' | 'bridge' | 'duel';

export interface PresetShape {
  parts: Part[];
  /** Where the shape's middle sits, as a fraction of the tunnel height. */
  at: number;
  /** Tilt in degrees, nose up. Only the wing uses it. */
  angle?: number;
}

export interface Preset {
  id: PresetId;
  /** Full name, and the short one that fits on its button. */
  name: string;
  label: string;
  /** Largest share of the tunnel's width and height the whole preset may take. */
  fit: [number, number];
  shapes: PresetShape[];
}

/** NACA four digit aerofoil of chord 1, leading edge at x = -0.5. `camber` and `thick` are fractions of the chord. */
function aerofoil(camber: number, thick: number, steps = 40): number[] {
  const top: number[] = [], bottom: number[] = [];
  const p = 0.4;
  for (let k = 0; k <= steps; k++) {
    const x = 0.5 * (1 - Math.cos((Math.PI * k) / steps)); // more points near the nose and tail
    const yt = 5 * thick * (0.2969 * Math.sqrt(x) - 0.126 * x - 0.3516 * x * x + 0.2843 * x ** 3 - 0.1036 * x ** 4);
    const yc = x < p ? (camber / (p * p)) * (2 * p * x - x * x) : (camber / ((1 - p) * (1 - p))) * (1 - 2 * p + 2 * p * x - x * x);
    top.push(x - 0.5, yc + yt);
    bottom.unshift(x - 0.5, yc - yt);
  }
  return [...top, ...bottom];
}

const disc = (x: number, y: number, r: number): Part => ({ line: [x, y, x, y], r });

const car: Part[] = [
  // body: nose, cockpit, air intake, engine cover, floor
  { poly: [0, 0.36, 0.9, 0.47, 1.55, 0.57, 1.85, 0.82, 2.25, 1.0, 2.6, 1.01, 3.3, 0.7, 4.0, 0.58, 4.25, 0.56, 4.25, 0.32, 3.0, 0.26, 1.2, 0.26, 0.3, 0.29] },
  { line: [-0.1, 0.2, 0.5, 0.13], r: 0.06 }, // front wing
  { line: [0.1, 0.18, 0.3, 0.32], r: 0.05 }, // and what holds it to the nose
  { line: [4.25, 0.56, 4.32, 1.02], r: 0.05 }, // rear wing strut
  { line: [3.9, 1.0, 4.62, 1.15], r: 0.07 }, // rear wing
  disc(0.95, 0.39, 0.39),
  disc(3.6, 0.39, 0.39),
];

const cyclist: Part[] = [
  { ring: [0.36, 0.36, 0.33], r: 0.03 },
  { ring: [1.42, 0.36, 0.33], r: 0.03 },
  // frame: fork, top tube, down tube, seat tube, stays
  { line: [0.36, 0.36, 0.56, 0.93], r: 0.025 },
  { line: [0.56, 0.9, 1.1, 0.92], r: 0.025 },
  { line: [0.58, 0.82, 0.96, 0.4], r: 0.025 },
  { line: [1.13, 1.0, 0.96, 0.4], r: 0.025 },
  { line: [0.96, 0.4, 1.42, 0.36], r: 0.025 },
  { line: [1.11, 0.93, 1.42, 0.36], r: 0.02 },
  // rider: torso, head, arm, thigh, shin
  { line: [1.1, 1.08, 0.66, 1.4], r: 0.12 },
  disc(0.5, 1.55, 0.115),
  { line: [0.68, 1.36, 0.5, 1.02], r: 0.045 },
  { line: [1.08, 1.04, 0.78, 0.82], r: 0.075 },
  { line: [0.78, 0.82, 0.9, 0.42], r: 0.055 },
];

const bridge: Part[] = [
  { poly: [-2.5, -0.09, 2.5, -0.09, 2.5, 0.09, -2.5, 0.09] }, // deck
  { poly: [-2.5, -0.5, -2.36, -0.5, -2.36, 0.5, -2.5, 0.5] }, // edge girders
  { poly: [2.36, -0.5, 2.5, -0.5, 2.5, 0.5, 2.36, 0.5] },
];

export const PRESETS: Preset[] = [
  { id: 'car', name: 'Race car', label: 'Car', fit: [0.5, 0.22], shapes: [{ parts: car, at: 0.5 }] },
  { id: 'wing', name: 'Wing', label: 'Wing', fit: [0.46, 0.3], shapes: [{ parts: [{ poly: aerofoil(0.04, 0.15) }], at: 0.5, angle: 6 }] },
  { id: 'cyclist', name: 'Cyclist', label: 'Cyclist', fit: [0.42, 0.3], shapes: [{ parts: cyclist, at: 0.52 }] },
  { id: 'bridge', name: 'Bridge deck', label: 'Bridge', fit: [0.4, 0.2], shapes: [{ parts: bridge, at: 0.5 }] },
  {
    id: 'duel',
    name: 'Ball against teardrop',
    label: 'Duel',
    fit: [0.42, 0.56],
    // Same thickness for both, so the drag numbers compare like for like.
    shapes: [
      { parts: [disc(0, 0, 0.5)], at: 0.29 },
      { parts: [{ poly: aerofoil(0, 0.285).map((v) => v * 3.5) }], at: 0.71 },
    ],
  },
];

function bounds(parts: Part[]): [number, number, number, number] {
  let xa = Infinity, ya = Infinity, xb = -Infinity, yb = -Infinity;
  const grow = (x: number, y: number, r: number) => {
    xa = Math.min(xa, x - r);
    xb = Math.max(xb, x + r);
    ya = Math.min(ya, y - r);
    yb = Math.max(yb, y + r);
  };
  for (const part of parts) {
    if ('poly' in part) for (let k = 0; k < part.poly.length; k += 2) grow(part.poly[k], part.poly[k + 1], 0);
    else if ('line' in part) {
      grow(part.line[0], part.line[1], part.r);
      grow(part.line[2], part.line[3], part.r);
    } else grow(part.ring[0], part.ring[1], part.ring[2] + part.r);
  }
  return [xa, ya, xb, yb];
}

/** Cells per preset unit so the whole preset fits its share of the tunnel. */
export function presetScale(preset: Preset, w: number, h: number): number {
  let wide = 0, tall = 0;
  for (const shape of preset.shapes) {
    const [xa, ya, xb, yb] = bounds(shape.parts);
    wide = Math.max(wide, xb - xa);
    tall += yb - ya;
  }
  return Math.min((preset.fit[0] * w) / wide, (preset.fit[1] * h) / tall);
}

/**
 * Draw one shape of a preset into the grid with the given id.
 * (cx, cy) is where the middle of its bounding box goes, in cells.
 */
export function stampShape(g: Grid, shape: PresetShape, id: number, cx: number, cy: number, scale: number, angle = shape.angle ?? 0): void {
  const [xa, ya, xb, yb] = bounds(shape.parts);
  const mx = (xa + xb) / 2, my = (ya + yb) / 2;
  const a = (angle * Math.PI) / 180;
  const cos = Math.cos(a), sin = Math.sin(a);
  // Shape units (y up) to cells (y down). Nose up means the upwind end rises on screen.
  const tx = (x: number, y: number) => cx + scale * ((x - mx) * cos + (y - my) * sin);
  const ty = (x: number, y: number) => cy - scale * (-(x - mx) * sin + (y - my) * cos);
  const thick = (r: number) => Math.max(1.3, r * scale); // never thinner than the grid can hold
  for (const part of shape.parts) {
    if ('poly' in part) {
      const pts = new Float64Array(part.poly.length);
      for (let k = 0; k < pts.length; k += 2) {
        pts[k] = tx(part.poly[k], part.poly[k + 1]);
        pts[k + 1] = ty(part.poly[k], part.poly[k + 1]);
      }
      fillPolygon(g, pts, id);
    } else if ('line' in part) {
      const [x0, y0, x1, y1] = part.line;
      stampCapsule(g, tx(x0, y0), ty(x0, y0), tx(x1, y1), ty(x1, y1), thick(part.r), id);
    } else {
      const [x, y, radius] = part.ring;
      const steps = 48;
      for (let k = 0; k < steps; k++) {
        const a0 = (2 * Math.PI * k) / steps, a1 = (2 * Math.PI * (k + 1)) / steps;
        const x0 = x + radius * Math.cos(a0), y0 = y + radius * Math.sin(a0);
        const x1 = x + radius * Math.cos(a1), y1 = y + radius * Math.sin(a1);
        stampCapsule(g, tx(x0, y0), ty(x0, y0), tx(x1, y1), ty(x1, y1), thick(part.r), id);
      }
    }
  }
}
