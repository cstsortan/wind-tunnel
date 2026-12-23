import { describe, expect, it } from 'vitest';
import { PRESETS } from '../src/shapes/presets';
import { World } from '../src/world';

function world(): World {
  const w = new World();
  w.resize(120, 90, 1, 10);
  return w;
}

/** Draw a closed square outline the way a finger would: one stroke per side. */
function square(w: World, x0: number, y0: number, x1: number, y1: number): number {
  const id = w.strokeId(x0, y0, 2);
  const corners = [x0, y0, x1, y0, x1, y1, x0, y1, x0, y0];
  for (let k = 0; k + 3 < corners.length; k += 2) w.stroke(corners[k], corners[k + 1], corners[k + 2], corners[k + 3], 1.6, id);
  w.endStroke(id);
  return id;
}

describe('drawing', () => {
  it('fills an outline that closes up, and leaves an open line a wall', () => {
    const w = world();
    const id = square(w, 30, 30, 60, 50);
    expect(w.ids[40 * w.w + 45]).toBe(id); // the middle is solid now

    const open = w.strokeId(80, 20, 2);
    w.stroke(80, 20, 100, 20, 1.6, open);
    w.stroke(100, 20, 100, 40, 1.6, open);
    w.endStroke(open);
    expect(open).not.toBe(id);
    expect(w.ids[30 * w.w + 90]).toBe(0); // nothing enclosed, nothing filled
  });

  it('erases, and moves a shape without leaving the screen', () => {
    const w = world();
    const id = square(w, 30, 30, 60, 50);
    w.stroke(45, 20, 45, 60, 3, 0);
    expect(w.ids[40 * w.w + 45]).toBe(0);

    w.grab(id);
    w.drag(-500, -500);
    w.drop();
    const [e] = w.extents();
    expect([e.x0, e.y0]).toEqual([w.margin, w.margin]); // stopped at the edge of what is on screen
  });
});

describe('ready-made shapes', () => {
  it('fit on screen, one id per shape', () => {
    const w = world();
    for (const preset of PRESETS) {
      w.loadPreset(preset.id);
      const extents = w.extents();
      expect(extents.length, preset.id).toBe(preset.shapes.length);
      for (const e of extents) {
        expect(e.x0, preset.id).toBeGreaterThanOrEqual(w.margin);
        expect(e.y0, preset.id).toBeGreaterThanOrEqual(w.margin);
        expect(e.x1, preset.id).toBeLessThan(w.w - w.margin);
        expect(e.y1, preset.id).toBeLessThan(w.h - w.margin);
      }
    }
  });

  it('the wing tilts until something takes a bite out of it', () => {
    const w = world();
    w.loadPreset('wing');
    const flat = w.extents()[0];
    w.tiltWing(25);
    const steep = w.extents()[0];
    expect(steep.y1 - steep.y0).toBeGreaterThan(flat.y1 - flat.y0);
    w.stroke(steep.x0, (steep.y0 + steep.y1) / 2, steep.x1, (steep.y0 + steep.y1) / 2, 2, 0);
    expect(w.wing).toBeNull();
  });
});
