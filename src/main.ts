import type { Backend } from './gpu/backend';
import { createWebGL2 } from './gpu/webgl2';
import { createWebGPU } from './gpu/webgpu';
import { LEGENDS, makeLook } from './look';
import { populations } from './sim/lattice';
import type { StepParams } from './sim/lattice';
import { buildMask } from './sim/mask';
import { PRESETS, presetScale, stampShape } from './shapes/presets';
import type { PresetId } from './shapes/presets';
import type { Extent } from './world';
import { World } from './world';

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const stage = $('stage'), callouts = $('callouts'), hint = $('hint'), notice = $('notice');
const legend = $('legend'), tilt = $('tilt'), tiltRange = $<HTMLInputElement>('tilt-range'), windRange = $<HTMLInputElement>('wind');
let canvas = $<HTMLCanvasElement>('tunnel');

const track = (name: string, data?: Record<string, string | number>) => (window as { umami?: { track(n: string, d?: object): void } }).umami?.track(name, data);

// ?gl forces the WebGL2 path, to try the fallback on a device that has WebGPU.
const forceGL = new URLSearchParams(location.search).has('gl');
const phone = matchMedia('(pointer: coarse)').matches;
const look = makeLook();
const world = new World();

let backend: Backend | null = null;
let cell = 0; // CSS pixels per grid cell
let edge = 0; // CSS pixels of tunnel hidden beyond each side of the screen
let maskBytes = new Uint8Array(0);
let tool: 'draw' | 'erase' | 'move' = 'draw';
let view = 0;
let preset: PresetId | null = 'car';
let wind = 0; // current wind speed in cells per step, eased towards the slider
let prime = true; // fill the tunnel with smoke lines on the next frame
let baseSteps = 12, steps = 12, budget = 0, frameMs = 16.7, frames = 0, last = 0, travel = 0;
let extents: Extent[] = [];
let narrow = 1; // what the forces are multiplied by to allow for the shapes narrowing the tunnel
let settleUntil = 0; // forces are not shown until the air has settled after a change
const averages = new Map<number, { drag: number; lift: number; n: number }>();
const labels = new Map<number, HTMLElement>();

/** What the wind slider (0 to 100) means: faster air, and thinner air, so the flow gets wilder. */
function physics(): StepParams & { target: number } {
  const t = Number(windRange.value) / 100;
  const viscosity = 0.06 * Math.pow(0.0009 / 0.06, t);
  return { target: 0.025 + 0.085 * t, uIn: wind, tau0: 3 * viscosity + 0.5, smag: 0.5, sponge: world.margin };
}

async function boot(): Promise<void> {
  try {
    backend = (forceGL ? null : await createWebGPU(canvas, look).catch(() => null)) ?? createWebGL2(canvas, look);
  } catch (error) {
    notice.textContent = 'This browser cannot run the wind tunnel: it needs WebGPU, or WebGL2 with float textures. A current Safari, Chrome, Edge or Firefox will do.';
    notice.hidden = false;
    console.error(error);
    return;
  }
  backend.onLost = () => {
    // The graphics context went away (long spell in the background, driver reset): start afresh on a new canvas.
    const fresh = canvas.cloneNode() as HTMLCanvasElement;
    canvas.replaceWith(fresh);
    canvas = fresh;
    listen();
    void boot();
  };
  layout(true);
}

/** Fit the canvas and the grid to the space the tunnel has on screen. `fresh`: the backend is new and holds nothing yet. */
function layout(fresh = false): void {
  if (!backend) return;
  const { width, height } = stage.getBoundingClientRect();
  if (width < 8 || height < 8) return;
  // About 70 thousand cells on screen on a phone, twice that on a computer.
  const size = Math.max(1.4, Math.sqrt((width * height) / (phone ? 70_000 : 150_000)));
  const seenW = Math.round(width / size), seenH = Math.round(height / size);
  // The tunnel reaches a little past the screen on every side. Out there the air is eased
  // back to the plain wind, which swallows sound waves before they can bounce back in.
  const margin = Math.max(10, Math.round(Math.min(seenW, seenH) * 0.07));
  const w = seenW + 2 * margin, h = seenH + 2 * margin;
  const changed = Math.abs(w - world.w) > 2 || Math.abs(h - world.h) > 2;
  if (changed) {
    const first = world.w === 0;
    world.resize(w, h, first ? 1 : cell / size, margin);
    if (first && preset) world.loadPreset(preset);
  }
  cell = width / (world.w - 2 * world.margin);
  edge = world.margin * cell;
  const cellY = height / (world.h - 2 * world.margin);
  const dpr = Math.min(window.devicePixelRatio || 1, 3);
  canvas.width = Math.round(world.w * cell * dpr);
  canvas.height = Math.round(world.h * cellY * dpr);
  Object.assign(canvas.style, { left: `${-edge}px`, top: `${-world.margin * cellY}px`, width: `${world.w * cell}px`, height: `${world.h * cellY}px` });
  if (!changed && !fresh) return;
  maskBytes = new Uint8Array(world.w * world.h * 4);
  backend.resize(world.w, world.h, 3);
  world.dirty = true;
  baseSteps = steps = Math.max(6, Math.min(30, Math.round((world.w - 2 * world.margin) / 21)));
  // Start with the wind already blowing everywhere, so the first thing on screen is a steady stream.
  wind = physics().target;
  const blowing = populations(new Float64Array(9), 0, wind, 0), n = world.w * world.h;
  const state = new Float32Array(9 * n);
  for (let i = 0; i < 9; i++) state.fill(blowing[i], i * n, (i + 1) * n);
  backend.setState(state);
  prime = true;
  syncTilt();
}

function frame(now: number): void {
  requestAnimationFrame(frame);
  const dt = Math.min(100, now - last);
  last = now;
  if (!backend || document.hidden || world.w === 0) return;

  if (world.dirty) {
    backend.setMask(buildMask(world.ids, world.w, world.h, maskBytes));
    world.dirty = false;
    extents = world.extents();
    // Shapes take up part of the tunnel's height, so the air squeezing past them runs faster than
    // the wind, and pushes harder. The usual correction: scale forces by (share left open) squared.
    let rows = 0;
    for (let y = 0; y < world.h; y++) if (world.ids.subarray(y * world.w, (y + 1) * world.w).some(Boolean)) rows++;
    narrow = (1 - rows / world.h) ** 2;
    settleUntil = now + 1400;
    averages.clear();
  }

  // Keep the pace: fewer steps per frame if the device falls behind, back up when it copes.
  frameMs += (dt - frameMs) * 0.05;
  if (++frames % 30 === 0) {
    if (frameMs > 21 && steps > 4) steps = Math.max(4, Math.floor(steps * 0.8));
    else if (frameMs < 17.6 && steps < baseSteps) steps++;
    showStats();
  }

  const p = physics();
  if (Math.abs(p.target - wind) > 0.03 * p.target) {
    // The wind is changing: forces lag behind it, so the numbers would mislead for a moment.
    settleUntil = now + 900;
    averages.clear();
  }
  wind += (p.target - wind) * (1 - Math.exp(-dt / 350));
  p.uIn = wind;
  budget = Math.min(budget + (steps * dt) / 16.667, steps * 2);
  const n = Math.floor(budget);
  budget -= n;
  if (n > 0) backend.step(n, p);
  travel = (travel + wind * n) % 46_000;
  backend.draw({ view, uIn: wind, steps: prime ? -1 : n, travel });
  prime = false;

  if (frames % 3 === 0) void backend.readForces().then((forces) => forces && showForces(forces, performance.now()));
}

/** Turn forces into drag (and lift) coefficients and put them on the labels. */
function showForces(forces: Float32Array, now: number): void {
  const q = 0.5 * wind * wind;
  const settled = now > settleUntil && wind > 0.015;
  const seen = new Set<number>();
  for (const e of extents) {
    const tall = e.y1 - e.y0 + 1, long = e.x1 - e.x0 + 1;
    if (e.cells < 30 || e.id > forces.length / 2) continue;
    seen.add(e.id);
    let label = labels.get(e.id);
    if (!label) {
      label = document.createElement('div');
      label.className = 'callout';
      callouts.append(label);
      labels.set(e.id, label);
    }
    // Above the shape, or below it when there is no room above.
    const below = e.y0 * cell - edge < 46;
    label.classList.toggle('below', below);
    label.style.left = `${Math.min(stage.clientWidth - 52, Math.max(52, ((e.x0 + e.x1 + 1) / 2) * cell - edge))}px`;
    label.style.top = `${(below ? (e.y1 + 1) * cell + 12 : e.y0 * cell - 12) - edge}px`;

    const isWing = world.wing?.id === e.id;
    let text = isWing ? 'lift <b>…</b><br>drag <b>…</b>' : 'drag <b>…</b>';
    if (settled) {
      // Drag is divided by the height the wind sees. A wing's drag and lift are both divided by its length, as is the custom.
      const drag = (narrow * forces[(e.id - 1) * 2]) / (q * (isWing ? long : tall)), lift = (narrow * -forces[(e.id - 1) * 2 + 1]) / (q * long);
      const a = averages.get(e.id) ?? { drag, lift, n: 0 };
      const k = Math.max(0.05, 1 / ++a.n);
      a.drag += (drag - a.drag) * k;
      a.lift += (lift - a.lift) * k;
      averages.set(e.id, a);
      const show = (v: number) => (Math.abs(v) < 0.005 ? 0 : v).toFixed(2); // never "-0.00"
      text = `drag <b>${show(a.drag)}</b>`;
      if (isWing) text = `lift <b>${show(a.lift)}</b><br>${text}`;
    }
    if (label.innerHTML !== text) label.innerHTML = text;
  }
  for (const [id, label] of labels)
    if (!seen.has(id)) {
      label.remove();
      labels.delete(id);
    }
}

function showStats(): void {
  if (!backend) return;
  $('stats').textContent = `${backend.detail}. A grid of ${world.w} by ${world.h} cells (${Math.round((world.w * world.h) / 1000)} thousand), ${steps} simulation steps per frame, ${Math.round(1000 / frameMs)} frames per second.`;
}

// --- drawing with a finger or the mouse ---

let pointer: { id: number; x: number; y: number; shape: number; grabX: number; grabY: number } | null = null;

function toCell(event: PointerEvent): [number, number] {
  const rect = canvas.getBoundingClientRect(), m = world.margin; // a finger that slides off screen stops at the edge
  const x = ((event.clientX - rect.left) / rect.width) * world.w, y = ((event.clientY - rect.top) / rect.height) * world.h;
  return [Math.max(m, Math.min(world.w - m, x)), Math.max(m, Math.min(world.h - m, y))];
}

function down(event: PointerEvent): void {
  if (pointer || !backend || event.button > 0) return;
  event.preventDefault();
  canvas.setPointerCapture(event.pointerId);
  hint.classList.add('gone');
  const [x, y] = toCell(event);
  pointer = { id: event.pointerId, x, y, shape: 0, grabX: x, grabY: y };
  if (tool === 'draw') {
    pointer.shape = world.strokeId(x, y, 9 / cell);
    setPreset(null);
  } else if (tool === 'move') {
    pointer.shape = world.pick(x, y, 26 / cell);
    if (pointer.shape) world.grab(pointer.shape);
  }
  move(event);
}

function move(event: PointerEvent): void {
  if (!pointer || event.pointerId !== pointer.id) return;
  const [x, y] = toCell(event);
  if (tool === 'draw') world.stroke(pointer.x, pointer.y, x, y, Math.max(1.6, 4.5 / cell), pointer.shape);
  else if (tool === 'erase') world.stroke(pointer.x, pointer.y, x, y, Math.max(3, 13 / cell), 0);
  else world.drag(x - pointer.grabX, y - pointer.grabY);
  pointer.x = x;
  pointer.y = y;
  if (world.dirty) syncTilt();
}

function up(event: PointerEvent): void {
  if (!pointer || event.pointerId !== pointer.id) return;
  if (tool === 'draw') {
    world.endStroke(pointer.shape);
    track('shape-drawn');
  } else if (tool === 'move') world.drop();
  pointer = null;
}

function listen(): void {
  canvas.addEventListener('pointerdown', down);
  canvas.addEventListener('pointermove', move);
  canvas.addEventListener('pointerup', up);
  canvas.addEventListener('pointercancel', up);
  canvas.classList.toggle('move', tool === 'move');
}

// --- controls ---

function press(buttons: NodeListOf<HTMLElement>, on: (b: HTMLElement) => boolean): void {
  for (const b of buttons) b.setAttribute('aria-pressed', String(on(b)));
}

const toolButtons = document.querySelectorAll<HTMLElement>('[data-tool]');
for (const button of toolButtons)
  button.addEventListener('click', () => {
    tool = button.dataset.tool as typeof tool;
    press(toolButtons, (b) => b === button);
    canvas.classList.toggle('move', tool === 'move');
  });

$('clear').addEventListener('click', () => {
  world.clear();
  setPreset(null);
  hint.classList.remove('gone');
});

const viewButtons = document.querySelectorAll<HTMLElement>('[data-view]');
for (const button of viewButtons)
  button.addEventListener('click', () => {
    view = Number(button.dataset.view);
    press(viewButtons, (b) => b === button);
    legend.hidden = view === 0;
    if (view > 0) {
      const [low, high, css] = LEGENDS[view - 1];
      $('legend-low').textContent = low;
      $('legend-high').textContent = high;
      $('legend-ramp').style.background = css;
    }
    track('view-changed', { view: button.textContent ?? '' });
  });

const WIND_WORDS: [number, string][] = [[12, 'calm'], [35, 'light air'], [62, 'breeze'], [85, 'strong'], [100, 'gale']];
function syncWind(): void {
  const word = WIND_WORDS.find(([upTo]) => Number(windRange.value) <= upTo)![1];
  $('wind-out').textContent = word;
  windRange.setAttribute('aria-valuetext', word);
}
windRange.addEventListener('input', syncWind);

tiltRange.addEventListener('input', () => {
  world.tiltWing(Number(tiltRange.value));
  $('tilt-out').textContent = `${tiltRange.value}°`;
});

/** The tilt slider is there while the wing is whole. */
function syncTilt(): void {
  tilt.hidden = !world.wing;
  hint.style.bottom = world.wing ? '74px' : '';
  if (world.wing) {
    tiltRange.value = String(world.wing.angle);
    $('tilt-out').textContent = `${world.wing.angle}°`;
  }
}

const shapeButtons = new Map<PresetId, HTMLElement>();
function setPreset(id: PresetId | null): void {
  preset = id;
  for (const [key, button] of shapeButtons) button.setAttribute('aria-pressed', String(key === id));
  syncTilt();
}

for (const item of PRESETS) {
  const button = document.createElement('button');
  button.type = 'button';
  // The icon is the shape itself, drawn small.
  const icon = document.createElement('canvas');
  const grid = { w: 104, h: 60, ids: new Uint8Array(104 * 60) };
  const scale = presetScale({ ...item, fit: [0.92, item.shapes.length > 1 ? 0.7 : 0.88] }, grid.w, grid.h);
  for (const shape of item.shapes) stampShape(grid, shape, 1, grid.w / 2, grid.h * (item.shapes.length > 1 ? shape.at : 0.5), scale, 0);
  icon.width = grid.w;
  icon.height = grid.h;
  const image = new ImageData(grid.w, grid.h);
  for (let k = 0; k < grid.ids.length; k++) if (grid.ids[k]) image.data.set([241, 246, 255, 255], k * 4);
  icon.getContext('2d')!.putImageData(image, 0, 0);
  button.append(icon, item.label);
  button.setAttribute('aria-label', item.name);
  button.setAttribute('aria-pressed', 'false');
  button.addEventListener('click', () => {
    world.loadPreset(item.id);
    setPreset(item.id);
    hint.classList.add('gone');
    track('preset-chosen', { preset: item.id });
  });
  shapeButtons.set(item.id, button);
  $('shapes').append(button);
}

const about = $<HTMLDialogElement>('about');
$('about-open').addEventListener('click', () => {
  showStats();
  if (about.showModal) about.showModal();
  else about.setAttribute('open', ''); // browsers from before <dialog>
});
about.addEventListener('click', (event) => {
  if (event.target === about) about.close(); // a tap on the backdrop
});

// For poking at it from the console while developing.
if (import.meta.env.DEV) Object.assign(window, { tunnel: { world, backend: () => backend, wind: () => wind } });

new ResizeObserver(() => layout()).observe(stage);
listen();
syncWind();
setPreset(preset);
await boot();
requestAnimationFrame(frame);
