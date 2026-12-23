import { RAMP_ROWS } from './gpu/backend';
import type { Look } from './gpu/backend';

// The colours of the tunnel: a blueprint. Prussian blue paper, white linework.
// The same values are in style.css; change them together.

type Stop = [at: number, hex: string];

const rgb = (hex: string): [number, number, number] => [1, 3, 5].map((k) => parseInt(hex.slice(k, k + 2), 16) / 255) as [number, number, number];

function ramp(out: Uint8Array, row: number, stops: Stop[]): void {
  for (let x = 0; x < 256; x++) {
    const t = x / 255;
    let k = 0;
    while (k < stops.length - 2 && t > stops[k + 1][0]) k++;
    const [a, b] = [stops[k], stops[k + 1]];
    const mix = Math.min(1, Math.max(0, (t - a[0]) / (b[0] - a[0])));
    const ca = rgb(a[1]), cb = rgb(b[1]);
    for (let c = 0; c < 3; c++) out[(row * 256 + x) * 4 + c] = Math.round(255 * (ca[c] + (cb[c] - ca[c]) * mix));
    out[(row * 256 + x) * 4 + 3] = 255;
  }
}

const PAPER = '#17376f';

// Smoke, by position across the tunnel: chalk white throughout.
const SMOKE: Stop[] = [[0, '#f1f6ff'], [1, '#f1f6ff']];
// Speed: still air is dark, fast air glows.
const SPEED: Stop[] = [[0, '#0b1838'], [0.3, '#1c4da6'], [0.55, '#3fb4d2'], [0.8, '#f4e56e'], [1, '#ff8442']];
// Pressure: suction is icy, push is hot, in between is plain paper.
const PRESSURE: Stop[] = [[0, '#e8fcff'], [0.27, '#4fc4e6'], [0.5, PAPER], [0.73, '#dc5a3c'], [1, '#ffd58a']];
// Spin: one way amber, the other way pale blue.
const SPIN: Stop[] = [[0, '#ffe08a'], [0.25, '#e0962f'], [0.5, '#112a5c'], [0.75, '#46a5dc'], [1, '#e9fbff']];

const css = (stops: Stop[]) => `linear-gradient(90deg, ${stops.map(([at, hex]) => `${hex} ${at * 100}%`).join(', ')})`;

/** For the key shown with each colour view: what the two ends mean, and the ramp as CSS. */
export const LEGENDS: [low: string, high: string, css: string][] = [
  ['still', 'fast', css(SPEED)],
  ['suction', 'push', css(PRESSURE)],
  ['turning left', 'right', css(SPIN)],
];

export function makeLook(): Look {
  const ramps = new Uint8Array(256 * RAMP_ROWS * 4);
  [SMOKE, SPEED, PRESSURE, SPIN].forEach((stops, row) => ramp(ramps, row, stops));
  return { ramps, background: rgb(PAPER), solid: rgb('#21488f'), rim: rgb('#f1f6ff') };
}
