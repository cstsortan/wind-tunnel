// Drawing solid shapes into the grid of cells. A cell is solid when its centre
// (x + 0.5, y + 0.5) falls inside the shape. All coordinates are in cells.

export interface Grid {
  w: number;
  h: number;
  /** Shape id per cell, 0 for air. */
  ids: Uint8Array;
}

/**
 * Every cell within `r` of the segment from (x0, y0) to (x1, y1) becomes `id`;
 * with id 0 it erases. Unless `over` is set, cells that already belong to a shape are left alone.
 * Returns how many cells changed; `hit`, if given, gets a 1 at every id that was painted over.
 */
export function stampCapsule(g: Grid, x0: number, y0: number, x1: number, y1: number, r: number, id: number, over = id === 0, hit?: Uint8Array): number {
  const dx = x1 - x0, dy = y1 - y0;
  const len2 = dx * dx + dy * dy;
  const xa = Math.max(0, Math.floor(Math.min(x0, x1) - r)), xb = Math.min(g.w - 1, Math.ceil(Math.max(x0, x1) + r));
  const ya = Math.max(0, Math.floor(Math.min(y0, y1) - r)), yb = Math.min(g.h - 1, Math.ceil(Math.max(y0, y1) + r));
  let changed = 0;
  for (let y = ya; y <= yb; y++) {
    for (let x = xa; x <= xb; x++) {
      const px = x + 0.5 - x0, py = y + 0.5 - y0;
      const t = len2 > 0 ? Math.max(0, Math.min(1, (px * dx + py * dy) / len2)) : 0;
      const ex = px - t * dx, ey = py - t * dy;
      if (ex * ex + ey * ey > r * r) continue;
      const cell = y * g.w + x;
      if (g.ids[cell] === id || (!over && g.ids[cell] !== 0)) continue;
      if (hit) hit[g.ids[cell]] = 1;
      g.ids[cell] = id;
      changed++;
    }
  }
  return changed;
}

/** Fill a closed polygon given as flat [x0, y0, x1, y1, ...]. Air cells only. */
export function fillPolygon(g: Grid, pts: ArrayLike<number>, id: number): void {
  const n = pts.length / 2;
  let ya = Infinity, yb = -Infinity;
  for (let k = 0; k < n; k++) {
    ya = Math.min(ya, pts[k * 2 + 1]);
    yb = Math.max(yb, pts[k * 2 + 1]);
  }
  const hits: number[] = [];
  for (let y = Math.max(0, Math.floor(ya)); y <= Math.min(g.h - 1, Math.ceil(yb)); y++) {
    const yc = y + 0.5;
    hits.length = 0;
    for (let k = 0; k < n; k++) {
      const ax = pts[k * 2], ay = pts[k * 2 + 1];
      const bx = pts[((k + 1) % n) * 2], by = pts[((k + 1) % n) * 2 + 1];
      if (ay <= yc === by <= yc) continue; // edge does not cross this row
      hits.push(ax + ((yc - ay) / (by - ay)) * (bx - ax));
    }
    hits.sort((a, b) => a - b);
    for (let k = 0; k + 1 < hits.length; k += 2) {
      const xa = Math.max(0, Math.ceil(hits[k] - 0.5)), xb = Math.min(g.w - 1, Math.ceil(hits[k + 1] - 0.5) - 1);
      for (let x = xa; x <= xb; x++) if (g.ids[y * g.w + x] === 0) g.ids[y * g.w + x] = id;
    }
  }
}

/**
 * Air that a shape has closed off from the rest of the tunnel becomes part of
 * that shape, so a drawn outline turns into a solid body. Returns the number of cells filled.
 */
export function fillEnclosed(g: Grid, id: number): number {
  const { w, h, ids } = g;
  const open = new Uint8Array(w * h);
  const stack: number[] = [];
  const visit = (cell: number) => {
    if (ids[cell] === 0 && !open[cell]) {
      open[cell] = 1;
      stack.push(cell);
    }
  };
  for (let x = 0; x < w; x++) {
    visit(x);
    visit((h - 1) * w + x);
  }
  for (let y = 0; y < h; y++) {
    visit(y * w);
    visit(y * w + w - 1);
  }
  while (stack.length) {
    const cell = stack.pop()!;
    const x = cell % w;
    if (x > 0) visit(cell - 1);
    if (x < w - 1) visit(cell + 1);
    if (cell >= w) visit(cell - w);
    if (cell < w * (h - 1)) visit(cell + w);
  }
  // A pocket belongs to `id` only if `id` is part of its wall.
  let filled = 0;
  const pocket: number[] = [];
  for (let start = 0; start < w * h; start++) {
    if (ids[start] !== 0 || open[start]) continue;
    pocket.length = 0;
    let touches = false;
    stack.push(start);
    open[start] = 1;
    while (stack.length) {
      const cell = stack.pop()!;
      pocket.push(cell);
      const x = cell % w;
      for (const nb of [x > 0 ? cell - 1 : -1, x < w - 1 ? cell + 1 : -1, cell - w, cell + w]) {
        if (nb < 0 || nb >= w * h) continue;
        if (ids[nb] === id) touches = true;
        else if (ids[nb] === 0 && !open[nb]) {
          open[nb] = 1;
          stack.push(nb);
        }
      }
    }
    if (touches) {
      for (const cell of pocket) ids[cell] = id;
      filled += pocket.length;
    }
  }
  return filled;
}
