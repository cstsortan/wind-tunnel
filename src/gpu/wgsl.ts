import { MAX_OBJECTS, PI_MAX, RHO_MAX, RHO_MIN, SPONGE_NU, U_MAX } from '../sim/lattice';
import { RAMP_ROWS } from './backend';

// WebGPU shaders. They mirror src/sim/reference.ts line for line; read that first.
// The state lives in one buffer of 9 planes: src[i * cells + cell] is population i.

const f = (v: number) => (Number.isInteger(v) ? v.toFixed(1) : String(v));

const LATTICE = /* wgsl */ `
struct Params {
  wind: f32,
  tau0: f32,
  smag: f32,
  sponge: f32,
  size: vec2u,
}
const C = array<vec2i, 9>(vec2i(0, 0), vec2i(1, 0), vec2i(0, 1), vec2i(-1, 0), vec2i(0, -1), vec2i(1, 1), vec2i(-1, 1), vec2i(-1, -1), vec2i(1, -1));
const WT = array<f32, 9>(4.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0);
const OPP = array<u32, 9>(0u, 3u, 4u, 1u, 2u, 7u, 8u, 5u, 6u);

fn eqDev(i: u32, d: f32, u: vec2f) -> f32 {
  let cu = dot(vec2f(C[i]), u);
  return WT[i] * (d + (1.0 + d) * (3.0 * cu + 4.5 * cu * cu - 1.5 * dot(u, u)));
}
`;

export const STEP = /* wgsl */ `${LATTICE}
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;
@group(0) @binding(3) var mask: texture_2d<f32>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= P.size.x || id.y >= P.size.y) { return; }
  let p = vec2i(id.xy);
  let size = vec2i(P.size);
  let n = P.size.x * P.size.y;
  let cell = id.y * P.size.x + id.x;
  let m = textureLoad(mask, p, 0);
  var o: array<f32, 9>; // zero: still air, also what a solid cell holds
  let bits = u32(m.r * 255.0 + 0.5);

  // Streaming: pull each population from the neighbour it comes from.
  var f: array<f32, 9>;
  f[0] = src[cell];
  for (var i = 1u; i < 9u; i++) {
    let s = p - C[i];
    if ((bits & (1u << (i - 1u))) != 0u) { f[i] = src[OPP[i] * n + cell]; }
    else if (s.x < 0 || s.y < 0 || s.y >= size.y) { f[i] = eqDev(i, 0.0, vec2f(P.wind, 0.0)); }
    else if (s.x >= size.x) { f[i] = src[i * n + cell]; }
    else { f[i] = src[i * n + u32(s.y) * P.size.x + u32(s.x)]; }
  }

  // Collision: regularised, with a Smagorinsky eddy viscosity.
  var d = 0.0; var jx = 0.0; var jy = 0.0; var sxx = 0.0; var syy = 0.0; var sxy = 0.0;
  for (var i = 0u; i < 9u; i++) {
    let c = vec2f(C[i]);
    let v = f[i];
    d += v; jx += c.x * v; jy += c.y * v;
    sxx += c.x * c.x * v; syy += c.y * c.y * v; sxy += c.x * c.y * v;
  }
  let rho = 1.0 + d;
  // A solid cell, or one that has blown up, goes back to rest.
  if (m.g == 0.0 && rho > ${f(RHO_MIN)} && rho < ${f(RHO_MAX)}) {
    var u = vec2f(jx, jy) / rho;
    let speed = length(u);
    if (speed > ${f(U_MAX)}) { u *= ${f(U_MAX)} / speed; }
    var pxx = sxx - d / 3.0 - rho * u.x * u.x;
    var pyy = syy - d / 3.0 - rho * u.y * u.y;
    var pxy = sxy - rho * u.x * u.y;
    var pmag = sqrt(pxx * pxx + 2.0 * pxy * pxy + pyy * pyy);
    if (pmag > ${f(PI_MAX)}) {
      let k = ${f(PI_MAX)} / pmag;
      pxx *= k; pyy *= k; pxy *= k; pmag = ${f(PI_MAX)};
    }
    let s = max(0.0, (f32(p.x) - (f32(size.x) - 1.0 - P.sponge)) / P.sponge);
    let tau0 = P.tau0 + 3.0 * ${f(SPONGE_NU)} * s * s;
    let tau = 0.5 * (tau0 + sqrt(tau0 * tau0 + P.smag * pmag / rho));
    let keep = 1.0 - 1.0 / tau;
    for (var i = 0u; i < 9u; i++) {
      let c = vec2f(C[i]);
      let neq = WT[i] * 4.5 * ((c.x * c.x - 1.0 / 3.0) * pxx + 2.0 * c.x * c.y * pxy + (c.y * c.y - 1.0 / 3.0) * pyy);
      o[i] = eqDev(i, d, u) + keep * neq;
    }
  }
  for (var i = 0u; i < 9u; i++) { dst[i * n + cell] = o[i]; }
}`;

const FULLSCREEN = /* wgsl */ `
struct VOut {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f,
}
@vertex
fn vs(@builtin(vertex_index) i: u32) -> VOut {
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  return VOut(vec4f(p.x * 2.0 - 1.0, 1.0 - p.y * 2.0, 0.0, 1.0), p);
}
`;

/** Velocity (xy) and density deviation (z) per cell, for drawing. */
export const MACRO = /* wgsl */ `${LATTICE}${FULLSCREEN}
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> src: array<f32>;

@fragment
fn fs(in: VOut) -> @location(0) vec4f {
  let p = vec2u(in.pos.xy);
  let n = P.size.x * P.size.y;
  let cell = p.y * P.size.x + p.x;
  var d = 0.0;
  var j = vec2f(0.0);
  for (var i = 0u; i < 9u; i++) {
    let g = src[i * n + cell];
    d += g;
    j += vec2f(C[i]) * g;
  }
  return vec4f(j / (1.0 + d), d, 1.0);
}`;

/** rows[y * ${MAX_OBJECTS} + k]: force on shape k + 1 from the walls it has in row y. Then the rows are added up. */
export const FORCE = /* wgsl */ `${LATTICE}
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var mask: texture_2d<f32>;
@group(0) @binding(3) var<storage, read_write> rows: array<vec2f>;

@compute @workgroup_size(1, 8)
fn perRow(@builtin(global_invocation_id) id: vec3u) {
  let y = id.y;
  if (y >= P.size.y) { return; }
  let n = P.size.x * P.size.y;
  var acc: array<vec2f, ${MAX_OBJECTS}>;
  for (var x = 0u; x < P.size.x; x++) {
    let p = vec2i(i32(x), i32(y));
    let m = textureLoad(mask, p, 0);
    let bits = u32(m.r * 255.0 + 0.5);
    if (bits == 0u || m.g > 0.0) { continue; }
    let cell = y * P.size.x + x;
    for (var i = 1u; i < 9u; i++) {
      if ((bits & (1u << (OPP[i] - 1u))) == 0u) { continue; }
      let shape = u32(textureLoad(mask, p + C[i], 0).g * 255.0 + 0.5);
      if (shape == 0u || shape > ${MAX_OBJECTS}u) { continue; }
      acc[shape - 1u] += 2.0 * src[i * n + cell] * vec2f(C[i]);
    }
  }
  for (var k = 0u; k < ${MAX_OBJECTS}u; k++) { rows[y * ${MAX_OBJECTS}u + k] = acc[k]; }
}`;

export const FORCE_SUM = /* wgsl */ `
struct Params {
  wind: f32,
  tau0: f32,
  smag: f32,
  sponge: f32,
  size: vec2u,
}
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> rows: array<vec2f>;
@group(0) @binding(2) var<storage, read_write> total: array<vec2f>;

@compute @workgroup_size(${MAX_OBJECTS})
fn main(@builtin(global_invocation_id) id: vec3u) {
  var sum = vec2f(0.0);
  for (var y = 0u; y < P.size.y; y++) { sum += rows[y * ${MAX_OBJECTS}u + id.x]; }
  total[id.x] = sum;
}`;

/**
 * Smoke: carried along by looking up where each bit of air was a moment ago,
 * and fed in as thin lines at the inlet.
 */
export const DYE = /* wgsl */ `${FULLSCREEN}
@group(0) @binding(0) var<uniform> A: vec4f; // steps since last draw, time, number of smoke lines, fade
@group(0) @binding(1) var smooth_: sampler;
@group(0) @binding(2) var dyeTex: texture_2d<f32>;
@group(0) @binding(3) var macroTex: texture_2d<f32>;
@group(0) @binding(4) var maskTex: texture_2d<f32>;
@group(0) @binding(5) var rampTex: texture_2d<f32>;

// Catmull-Rom lookup: keeps thin lines thin where plain bilinear filtering would blur them.
fn sharp(uv: vec2f) -> vec4f {
  let size = vec2f(textureDimensions(dyeTex));
  let p = uv * size - 0.5;
  let i = floor(p);
  let t = p - i;
  let w0 = t * (-0.5 + t * (1.0 - 0.5 * t));
  let w1 = 1.0 + t * t * (-2.5 + 1.5 * t);
  let w2 = t * (0.5 + t * (2.0 - 1.5 * t));
  let w3 = t * t * (-0.5 + 0.5 * t);
  let w12 = w1 + w2;
  let c0 = (i - 0.5) / size;
  let c12 = (i + 0.5 + w2 / w12) / size;
  let c3 = (i + 2.5) / size;
  let sum = textureSampleLevel(dyeTex, smooth_, vec2f(c12.x, c0.y), 0.0) * w12.x * w0.y
    + textureSampleLevel(dyeTex, smooth_, vec2f(c0.x, c12.y), 0.0) * w0.x * w12.y
    + textureSampleLevel(dyeTex, smooth_, vec2f(c12.x, c12.y), 0.0) * w12.x * w12.y
    + textureSampleLevel(dyeTex, smooth_, vec2f(c3.x, c12.y), 0.0) * w3.x * w12.y
    + textureSampleLevel(dyeTex, smooth_, vec2f(c12.x, c3.y), 0.0) * w12.x * w3.y;
  let norm = w12.x * w0.y + w0.x * w12.y + w12.x * w12.y + w3.x * w12.y + w12.x * w3.y;
  // The sharper filter can overshoot; keep within what its neighbours hold.
  let near = textureSampleLevel(dyeTex, smooth_, uv, 0.0);
  return clamp(sum / norm, vec4f(0.0), max(near * 1.6, near + 0.02));
}

fn hash(n: f32) -> f32 { return fract(sin(n * 127.1) * 43758.5453); }

@fragment
fn fs(in: VOut) -> @location(0) vec4f {
  let grid = vec2f(textureDimensions(macroTex));
  let back = in.uv - textureSampleLevel(macroTex, smooth_, in.uv, 0.0).xy * A.x / grid;
  var dye = sharp(back) * A.w;
  if (back.y < 0.0 || back.y > 1.0) { dye = vec4f(0.0); } // air from outside carries no smoke
  dye *= 1.0 - smoothstep(0.5, 0.95, textureSampleLevel(maskTex, smooth_, in.uv, 0.0).b);

  let t = in.uv.y * A.z;
  let k = floor(t);
  let off = (fract(t) - 0.5) * grid.y / A.z; // cells from the middle of the nearest smoke line
  let puff = 0.72 + 0.28 * sin(6.2832 * (A.y * 0.9 + hash(k)));
  let line = exp(-off * off / 0.9) * puff;
  let tint = textureSampleLevel(rampTex, smooth_, vec2f((k + 0.5) / A.z, 0.5 / ${RAMP_ROWS}.0), 0.0).rgb;
  let inlet = 1.0 - smoothstep(1.0, 3.0, in.uv.x * grid.x);
  return mix(dye, vec4f(tint * line, line), inlet);
}`;

/** The picture: one of four views of the flow, with the shapes drawn on top. */
export const DISPLAY = /* wgsl */ `${FULLSCREEN}
struct Look {
  v: vec4f, // view, wind speed, device pixels per cell, device pixels per CSS pixel
  paper: vec4f,
  solid: vec4f,
  line: vec4f,
}
@group(0) @binding(0) var<uniform> L: Look;
@group(0) @binding(1) var smooth_: sampler;
@group(0) @binding(2) var dyeTex: texture_2d<f32>;
@group(0) @binding(3) var macroTex: texture_2d<f32>;
@group(0) @binding(4) var maskTex: texture_2d<f32>;
@group(0) @binding(5) var rampTex: texture_2d<f32>;

fn ramp(t: f32, row: f32) -> vec3f {
  return textureSampleLevel(rampTex, smooth_, vec2f(clamp(t, 0.002, 0.998), (row + 0.5) / ${RAMP_ROWS}.0), 0.0).rgb;
}
fn macroAt(uv: vec2f) -> vec4f { return textureSampleLevel(macroTex, smooth_, uv, 0.0); }
fn maskAt(uv: vec2f) -> f32 { return textureSampleLevel(maskTex, smooth_, uv, 0.0).b; }

@fragment
fn fs(in: VOut) -> @location(0) vec4f {
  let uv = in.uv;
  let cell = 1.0 / vec2f(textureDimensions(macroTex));
  let mc = macroAt(uv);
  let dye = max(textureSampleLevel(dyeTex, smooth_, uv, 0.0), vec4f(0.0));
  let wind = max(L.v.y, 1e-4);

  // Paper, a touch darker towards the edges.
  let q = uv - 0.5;
  var col = L.paper.rgb * (1.0 - 0.55 * dot(q, q));
  var smoke = 1.0;
  if (L.v.x > 2.5) {
    let curl = macroAt(uv + vec2f(cell.x, 0.0)).y - macroAt(uv - vec2f(cell.x, 0.0)).y
      - macroAt(uv + vec2f(0.0, cell.y)).x + macroAt(uv - vec2f(0.0, cell.y)).x;
    let t = curl / wind * 2.2;
    col = ramp(0.5 + 0.5 * t / (1.0 + abs(t)), 3.0);
    smoke = 0.22;
  } else if (L.v.x > 1.5) {
    let cp = mc.z / 3.0 / (0.5 * wind * wind);
    col = ramp(0.5 + 0.5 * cp / (1.2 + abs(cp)), 2.0);
    smoke = 0.22;
  } else if (L.v.x > 0.5) {
    col = ramp(length(mc.xy) / wind / 1.9, 1.0);
    smoke = 0.22;
  }
  col = col * (1.0 - smoke * min(dye.a, 1.0)) + dye.rgb * smoke;

  // Shapes: hatched like a cut section on a drawing, with a clean outline.
  let cov = maskAt(uv);
  let wide = max(max(maskAt(uv + vec2f(cell.x, 0.0) * 0.7), maskAt(uv - vec2f(cell.x, 0.0) * 0.7)),
    max(maskAt(uv + vec2f(0.0, cell.y) * 0.7), maskAt(uv - vec2f(0.0, cell.y) * 0.7)));
  let inside = smoothstep(0.42, 0.58, cov);
  let edge = smoothstep(0.3, 0.5, max(cov, wide)) - smoothstep(0.55, 0.8, cov);
  let pitch = 7.0 * L.v.w;
  let stripe = abs(fract((in.pos.x + in.pos.y) / pitch) - 0.5) * pitch;
  let hatch = 1.0 - smoothstep(0.45 * L.v.w, 1.1 * L.v.w, stripe);
  let body = mix(L.solid.rgb, L.line.rgb, hatch * 0.5);
  col = mix(col, body, inside);
  col = mix(col, L.line.rgb, clamp(edge, 0.0, 1.0));
  return vec4f(col, 1.0);
}`;
