import { CX, CY } from './lattice';

/**
 * Turns the map of shape ids (0 = air) into the 4 bytes per cell that the GPU reads:
 *   byte 0: bit i-1 is set when the cell that population i arrives from is solid,
 *   byte 1: the cell's own shape id,
 *   byte 2: 255 when solid (sampled with filtering to draw smooth edges),
 *   byte 3: unused.
 * Cells outside the grid count as air; the simulation handles the borders itself.
 */
export function buildMask(ids: Uint8Array, w: number, h: number, out = new Uint8Array(w * h * 4)): Uint8Array {
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const cell = y * w + x;
      let bits = 0;
      for (let i = 1; i < 9; i++) {
        const sx = x - CX[i];
        const sy = y - CY[i];
        if (sx >= 0 && sy >= 0 && sx < w && sy < h && ids[sy * w + sx] !== 0) bits |= 1 << (i - 1);
      }
      const o = cell * 4;
      out[o] = bits;
      out[o + 1] = ids[cell];
      out[o + 2] = ids[cell] ? 255 : 0;
      out[o + 3] = 0;
    }
  }
  return out;
}
