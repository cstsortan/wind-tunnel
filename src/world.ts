import { MAX_OBJECTS } from './sim/lattice';
import { PRESETS, presetScale, stampShape } from './shapes/presets';
import type { PresetId, PresetShape } from './shapes/presets';
import { fillEnclosed, stampCapsule } from './shapes/raster';
import type { Grid } from './shapes/raster';

/** A tiltable ready-made shape, remembered so it can be redrawn at another angle. */
interface Tiltable {
  shape: PresetShape;
  cx: number;
  cy: number;
  scale: number;
  angle: number;
}

/** Where a shape is, for labelling and for normalising its forces. */
export interface Extent {
  id: number;
  x0: number;
  y0: number;
  x1: number;
  y1: number;
  cells: number;
}

/**
 * Everything solid in the tunnel: one shape id per cell, 0 for air.
 * Each separate shape has its own id so its drag can be measured on its own.
 */
export class World implements Grid {
  w = 0;
  h = 0;
  /** Cells on every side that are simulated but lie off screen: the tunnel is bigger than its window. */
  margin = 0;
  ids = new Uint8Array(0);
  /** Set whenever `ids` changes; the caller clears it after uploading. */
  dirty = true;
  /** The wing, while it is still intact. */
  wing: (Tiltable & { id: number }) | null = null;
  private held: { id: number; cells: Int32Array; dx: number; dy: number; x0: number; y0: number; x1: number; y1: number } | null = null;

  /**
   * Change the grid. Shapes keep their size on screen (`zoom` is new cells per old cell)
   * and their place relative to the middle of the tunnel.
   */
  resize(w: number, h: number, zoom: number, margin = 0): void {
    const old = this.ids, ow = this.w, oh = this.h;
    this.ids = new Uint8Array(w * h);
    this.w = w;
    this.h = h;
    this.margin = margin;
    for (let y = 0; y < h; y++) {
      const sy = Math.floor((y + 0.5 - h / 2) / zoom + oh / 2);
      if (sy < 0 || sy >= oh) continue;
      for (let x = 0; x < w; x++) {
        const sx = Math.floor((x + 0.5 - w / 2) / zoom + ow / 2);
        if (sx >= 0 && sx < ow) this.ids[y * w + x] = old[sy * ow + sx];
      }
    }
    if (this.wing) {
      const wing = this.wing;
      wing.cx = (wing.cx - ow / 2) * zoom + w / 2;
      wing.cy = (wing.cy - oh / 2) * zoom + h / 2;
      wing.scale *= zoom;
      this.redrawWing();
    }
    this.held = null;
    this.dirty = true;
  }

  clear(): void {
    this.ids.fill(0);
    this.wing = null;
    this.held = null;
    this.dirty = true;
  }

  loadPreset(id: PresetId): void {
    const preset = PRESETS.find((p) => p.id === id)!;
    this.clear();
    const m = this.margin, w = this.w - 2 * m, h = this.h - 2 * m; // the part on screen
    const scale = presetScale(preset, w, h);
    // Leave more room behind the shape than in front of it: the wake is the show.
    const cx = m + w * (w > h * 1.3 ? 0.33 : 0.4);
    preset.shapes.forEach((shape, k) => {
      const cy = m + h * shape.at;
      stampShape(this, shape, k + 1, cx, cy, scale);
      if (shape.angle !== undefined) this.wing = { id: k + 1, shape, cx, cy, scale, angle: shape.angle };
    });
  }

  /** Tilt the wing, nose up, in degrees. */
  tiltWing(angle: number): void {
    if (!this.wing) return;
    this.wing.angle = angle;
    this.redrawWing();
  }

  private redrawWing(): void {
    const wing = this.wing!;
    for (let cell = 0; cell < this.ids.length; cell++) if (this.ids[cell] === wing.id) this.ids[cell] = 0;
    stampShape(this, wing.shape, wing.id, wing.cx, wing.cy, wing.scale, wing.angle);
    this.dirty = true;
  }

  /** The shape under or near a point, or 0. */
  pick(x: number, y: number, reach: number): number {
    let best = 0, bestD = reach * reach;
    const r = Math.ceil(reach);
    for (let cy = Math.max(0, Math.floor(y) - r); cy <= Math.min(this.h - 1, Math.floor(y) + r); cy++)
      for (let cx = Math.max(0, Math.floor(x) - r); cx <= Math.min(this.w - 1, Math.floor(x) + r); cx++) {
        const id = this.ids[cy * this.w + cx];
        const d = (cx + 0.5 - x) ** 2 + (cy + 0.5 - y) ** 2;
        if (id && d <= bestD) {
          best = id;
          bestD = d;
        }
      }
    return best;
  }

  /**
   * The id a new stroke starting at (x, y) should paint with: the drawn shape it
   * touches, so several strokes build one shape, otherwise a fresh id.
   */
  strokeId(x: number, y: number, reach: number): number {
    const touched = this.pick(x, y, reach);
    if (touched && touched !== this.wing?.id) return touched;
    const used = new Uint8Array(256);
    for (let cell = 0; cell < this.ids.length; cell++) used[this.ids[cell]] = 1;
    for (let id = 1; id <= MAX_OBJECTS; id++) if (!used[id]) return id;
    return touched || MAX_OBJECTS; // every id taken: join the last shape
  }

  /** Paint (or with id 0, erase) a thick line. */
  stroke(x0: number, y0: number, x1: number, y1: number, r: number, id: number): void {
    const hit = new Uint8Array(256);
    if (stampCapsule(this, x0, y0, x1, y1, r, id, id === 0, hit) === 0) return;
    this.dirty = true;
    // A wing with a bite taken out of it is an ordinary shape: it can no longer be redrawn tilted.
    if (this.wing && hit[this.wing.id]) this.wing = null;
  }

  /** Call when a drawing stroke ends: an outline that closes up becomes a solid body. */
  endStroke(id: number): void {
    if (fillEnclosed(this, id) > 0) this.dirty = true;
  }

  /** Pick up a shape to move it. */
  grab(id: number): void {
    const cells: number[] = [];
    let x0 = this.w, y0 = this.h, x1 = 0, y1 = 0;
    for (let cell = 0; cell < this.ids.length; cell++)
      if (this.ids[cell] === id) {
        const x = cell % this.w, y = (cell - x) / this.w;
        cells.push(x, y);
        x0 = Math.min(x0, x);
        x1 = Math.max(x1, x);
        y0 = Math.min(y0, y);
        y1 = Math.max(y1, y);
      }
    this.held = { id, cells: Int32Array.from(cells), dx: 0, dy: 0, x0, y0, x1, y1 };
  }

  /** Move the held shape so it sits (dx, dy) cells from where it was picked up. It stays inside the tunnel. */
  drag(dx: number, dy: number): void {
    const held = this.held;
    if (!held) return;
    const m = this.margin;
    dx = Math.max(m - held.x0, Math.min(this.w - 1 - m - held.x1, Math.round(dx)));
    dy = Math.max(m - held.y0, Math.min(this.h - 1 - m - held.y1, Math.round(dy)));
    if (dx === held.dx && dy === held.dy) return;
    const { ids, w } = this;
    for (let cell = 0; cell < ids.length; cell++) if (ids[cell] === held.id) ids[cell] = 0;
    for (let k = 0; k < held.cells.length; k += 2) {
      const cell = (held.cells[k + 1] + dy) * w + held.cells[k] + dx;
      if (ids[cell] === 0) ids[cell] = held.id;
    }
    if (this.wing?.id === held.id) {
      this.wing.cx += dx - held.dx;
      this.wing.cy += dy - held.dy;
    }
    held.dx = dx;
    held.dy = dy;
    this.dirty = true;
  }

  drop(): void {
    this.held = null;
  }

  /** Bounding box and size of every shape. */
  extents(): Extent[] {
    const out = new Map<number, Extent>();
    for (let cell = 0; cell < this.ids.length; cell++) {
      const id = this.ids[cell];
      if (!id) continue;
      const x = cell % this.w, y = (cell - x) / this.w;
      const e = out.get(id);
      if (!e) out.set(id, { id, x0: x, y0: y, x1: x, y1: y, cells: 1 });
      else {
        e.x0 = Math.min(e.x0, x);
        e.x1 = Math.max(e.x1, x);
        e.y0 = Math.min(e.y0, y);
        e.y1 = Math.max(e.y1, y);
        e.cells++;
      }
    }
    return [...out.values()];
  }
}
