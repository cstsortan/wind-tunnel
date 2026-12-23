import { MAX_OBJECTS, PI_MAX, RHO_MAX, RHO_MIN, SPONGE_NU, U_MAX } from '../sim/lattice';
import { RAMP_ROWS } from './backend';

// WebGL2 shaders. They mirror src/sim/reference.ts line for line; read that first.
// The state lives in three float textures: populations 0-3, 4-7 and 8.

const f = (v: number) => (Number.isInteger(v) ? v.toFixed(1) : String(v));

export const VERTEX = /* glsl */ `#version 300 es
out vec2 vUv;
void main() {
  vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
  vUv = p;
  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}`;

const HEAD = /* glsl */ `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
`;

const LATTICE = /* glsl */ `
uniform sampler2D uG0, uG1, uG2, uMask;
const ivec2 C[9] = ivec2[9](ivec2(0, 0), ivec2(1, 0), ivec2(0, 1), ivec2(-1, 0), ivec2(0, -1), ivec2(1, 1), ivec2(-1, 1), ivec2(-1, -1), ivec2(1, -1));
const float WT[9] = float[9](4.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0);
const int OPP[9] = int[9](0, 3, 4, 1, 2, 7, 8, 5, 6);

float eqDev(int i, float d, vec2 u) {
  float cu = dot(vec2(C[i]), u);
  return WT[i] * (d + (1.0 + d) * (3.0 * cu + 4.5 * cu * cu - 1.5 * dot(u, u)));
}
float fetchG(int i, ivec2 p) {
  if (i < 4) return texelFetch(uG0, p, 0)[i];
  if (i < 8) return texelFetch(uG1, p, 0)[i - 4];
  return texelFetch(uG2, p, 0).r;
}
void fetchCell(ivec2 p, out float g[9]) {
  vec4 a = texelFetch(uG0, p, 0), b = texelFetch(uG1, p, 0);
  g = float[9](a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w, texelFetch(uG2, p, 0).r);
}
`;

export const STEP = /* glsl */ `${HEAD}${LATTICE}
uniform vec4 uP; // wind speed, tau0, smagorinsky, sponge width
layout(location = 0) out vec4 o0;
layout(location = 1) out vec4 o1;
layout(location = 2) out vec4 o2;

void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  ivec2 size = textureSize(uG0, 0);
  vec4 m = texelFetch(uMask, p, 0);
  o0 = vec4(0.0); o1 = vec4(0.0); o2 = vec4(0.0);
  if (m.g > 0.0) return; // solid
  int bits = int(m.r * 255.0 + 0.5);
  float own[9];
  fetchCell(p, own);

  // Streaming: pull each population from the neighbour it comes from.
  float f[9];
  f[0] = own[0];
  for (int i = 1; i < 9; i++) {
    ivec2 s = p - C[i];
    if ((bits & (1 << (i - 1))) != 0) f[i] = own[OPP[i]];
    else if (s.x < 0 || s.y < 0 || s.y >= size.y) f[i] = eqDev(i, 0.0, vec2(uP.x, 0.0));
    else if (s.x >= size.x) f[i] = own[i];
    else f[i] = fetchG(i, s);
  }

  // Collision: regularised, with a Smagorinsky eddy viscosity.
  float d = 0.0, jx = 0.0, jy = 0.0, sxx = 0.0, syy = 0.0, sxy = 0.0;
  for (int i = 0; i < 9; i++) {
    vec2 c = vec2(C[i]);
    float v = f[i];
    d += v; jx += c.x * v; jy += c.y * v;
    sxx += c.x * c.x * v; syy += c.y * c.y * v; sxy += c.x * c.y * v;
  }
  float rho = 1.0 + d;
  if (!(rho > ${f(RHO_MIN)} && rho < ${f(RHO_MAX)})) return; // blown up: back to rest
  vec2 u = vec2(jx, jy) / rho;
  float speed = length(u);
  if (speed > ${f(U_MAX)}) u *= ${f(U_MAX)} / speed;
  float pxx = sxx - d / 3.0 - rho * u.x * u.x;
  float pyy = syy - d / 3.0 - rho * u.y * u.y;
  float pxy = sxy - rho * u.x * u.y;
  float pmag = sqrt(pxx * pxx + 2.0 * pxy * pxy + pyy * pyy);
  if (pmag > ${f(PI_MAX)}) {
    float k = ${f(PI_MAX)} / pmag;
    pxx *= k; pyy *= k; pxy *= k; pmag = ${f(PI_MAX)};
  }
  float s = max(0.0, (float(p.x) - (float(size.x) - 1.0 - uP.w)) / uP.w);
  float tau0 = uP.y + 3.0 * ${f(SPONGE_NU)} * s * s;
  float tau = 0.5 * (tau0 + sqrt(tau0 * tau0 + uP.z * pmag / rho));
  float keep = 1.0 - 1.0 / tau;
  float o[9];
  for (int i = 0; i < 9; i++) {
    vec2 c = vec2(C[i]);
    float neq = WT[i] * 4.5 * ((c.x * c.x - 1.0 / 3.0) * pxx + 2.0 * c.x * c.y * pxy + (c.y * c.y - 1.0 / 3.0) * pyy);
    o[i] = eqDev(i, d, u) + keep * neq;
  }
  o0 = vec4(o[0], o[1], o[2], o[3]);
  o1 = vec4(o[4], o[5], o[6], o[7]);
  o2 = vec4(o[8], 0.0, 0.0, 1.0);
}`;

/** Velocity (xy) and density deviation (z) per cell, for drawing. */
export const MACRO = /* glsl */ `${HEAD}${LATTICE}
out vec4 o;
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  float g[9];
  fetchCell(p, g);
  float d = 0.0;
  vec2 j = vec2(0.0);
  for (int i = 0; i < 9; i++) { d += g[i]; j += vec2(C[i]) * g[i]; }
  o = vec4(j / (1.0 + d), d, 1.0);
}`;

/** Pixel (k, y): force on shape k + 1 from the walls it has in row y. */
export const FORCE_ROWS = /* glsl */ `${HEAD}${LATTICE}
out vec4 o;
void main() {
  ivec2 q = ivec2(gl_FragCoord.xy);
  int width = textureSize(uMask, 0).x;
  vec2 force = vec2(0.0);
  for (int x = 0; x < width; x++) {
    ivec2 p = ivec2(x, q.y);
    vec4 m = texelFetch(uMask, p, 0);
    int bits = int(m.r * 255.0 + 0.5);
    if (bits == 0 || m.g > 0.0) continue;
    for (int i = 1; i < 9; i++) {
      if ((bits & (1 << (OPP[i] - 1))) == 0) continue;
      int id = int(texelFetch(uMask, p + C[i], 0).g * 255.0 + 0.5);
      if (id == q.x + 1) force += 2.0 * fetchG(i, p) * vec2(C[i]);
    }
  }
  o = vec4(force, 0.0, 1.0);
}`;

/** Adds the rows up: pixel (k, 0) is the whole force on shape k + 1. */
export const FORCE_SUM = /* glsl */ `${HEAD}
uniform sampler2D uRows;
out vec4 o;
void main() {
  int k = int(gl_FragCoord.x);
  int rows = textureSize(uRows, 0).y;
  vec2 force = vec2(0.0);
  for (int y = 0; y < rows; y++) force += texelFetch(uRows, ivec2(k, y), 0).xy;
  o = vec4(force, 0.0, 1.0);
}`;

export const FORCE_COLUMNS = MAX_OBJECTS;

/**
 * Smoke: carried along by looking up where each bit of air was a moment ago,
 * and fed in as thin lines at the inlet.
 */
export const DYE = /* glsl */ `${HEAD}
uniform sampler2D uDye, uMacro, uMask, uRamps;
uniform vec4 uA; // steps since last draw, time, number of smoke lines, fade
in vec2 vUv;
out vec4 o;

// Catmull-Rom lookup: keeps thin lines thin where plain bilinear filtering would blur them.
vec4 sharp(sampler2D tex, vec2 uv) {
  vec2 size = vec2(textureSize(tex, 0));
  vec2 p = uv * size - 0.5;
  vec2 i = floor(p), t = p - i;
  vec2 w0 = t * (-0.5 + t * (1.0 - 0.5 * t));
  vec2 w1 = 1.0 + t * t * (-2.5 + 1.5 * t);
  vec2 w2 = t * (0.5 + t * (2.0 - 1.5 * t));
  vec2 w3 = t * t * (-0.5 + 0.5 * t);
  vec2 w12 = w1 + w2;
  vec2 c0 = (i - 0.5) / size, c12 = (i + 0.5 + w2 / w12) / size, c3 = (i + 2.5) / size;
  vec4 sum = texture(tex, vec2(c12.x, c0.y)) * w12.x * w0.y
    + texture(tex, vec2(c0.x, c12.y)) * w0.x * w12.y
    + texture(tex, vec2(c12.x, c12.y)) * w12.x * w12.y
    + texture(tex, vec2(c3.x, c12.y)) * w3.x * w12.y
    + texture(tex, vec2(c12.x, c3.y)) * w12.x * w3.y;
  float norm = w12.x * w0.y + w0.x * w12.y + w12.x * w12.y + w3.x * w12.y + w12.x * w3.y;
  // The sharper filter can overshoot; keep within what its neighbours hold.
  vec4 near = texture(tex, uv);
  return clamp(sum / norm, near * 0.0, max(near * 1.6, near + 0.02));
}

float hash(float n) { return fract(sin(n * 127.1) * 43758.5453); }

void main() {
  vec2 grid = vec2(textureSize(uMacro, 0));
  vec2 back = vUv - texture(uMacro, vUv).xy * uA.x / grid;
  vec4 dye = sharp(uDye, back) * uA.w;
  if (back.y < 0.0 || back.y > 1.0) dye = vec4(0.0); // air from outside carries no smoke
  dye *= 1.0 - smoothstep(0.5, 0.95, texture(uMask, vUv).b);

  float t = vUv.y * uA.z;
  float k = floor(t);
  float off = (fract(t) - 0.5) * grid.y / uA.z; // cells from the middle of the nearest smoke line
  float puff = 0.72 + 0.28 * sin(6.2832 * (uA.y * 0.9 + hash(k)));
  float line = exp(-off * off / 0.9) * puff;
  vec3 tint = texture(uRamps, vec2((k + 0.5) / uA.z, 0.5 / ${RAMP_ROWS}.0)).rgb;
  float inlet = 1.0 - smoothstep(1.0, 3.0, vUv.x * grid.x);
  o = mix(dye, vec4(tint * line, line), inlet);
}`;

/** The picture: one of four views of the flow, with the shapes drawn on top. */
export const DISPLAY = /* glsl */ `${HEAD}
uniform sampler2D uDye, uMacro, uMask, uRamps;
uniform vec4 uV; // view, wind speed, device pixels per cell, device pixels per CSS pixel
uniform vec3 uPaper, uSolid, uLine;
in vec2 vUv;
out vec4 o;

vec3 ramp(float t, float row) { return texture(uRamps, vec2(clamp(t, 0.002, 0.998), (row + 0.5) / ${RAMP_ROWS}.0)).rgb; }

void main() {
  vec2 uv = vec2(vUv.x, 1.0 - vUv.y);
  vec2 cell = 1.0 / vec2(textureSize(uMacro, 0));
  vec4 mc = texture(uMacro, uv);
  vec4 dye = max(texture(uDye, uv), 0.0);
  float wind = max(uV.y, 1e-4);

  // Paper, a touch darker towards the edges.
  vec2 q = vUv - 0.5;
  vec3 col = uPaper * (1.0 - 0.55 * dot(q, q));
  float smoke = 1.0;
  if (uV.x > 2.5) {
    float curl = texture(uMacro, uv + vec2(cell.x, 0.0)).y - texture(uMacro, uv - vec2(cell.x, 0.0)).y
      - texture(uMacro, uv + vec2(0.0, cell.y)).x + texture(uMacro, uv - vec2(0.0, cell.y)).x;
    float t = curl / wind * 2.2;
    col = ramp(0.5 + 0.5 * t / (1.0 + abs(t)), 3.0);
    smoke = 0.22;
  } else if (uV.x > 1.5) {
    float cp = mc.z / 3.0 / (0.5 * wind * wind);
    col = ramp(0.5 + 0.5 * cp / (1.2 + abs(cp)), 2.0);
    smoke = 0.22;
  } else if (uV.x > 0.5) {
    col = ramp(length(mc.xy) / wind / 1.9, 1.0);
    smoke = 0.22;
  }
  col = col * (1.0 - smoke * min(dye.a, 1.0)) + dye.rgb * smoke;

  // Shapes: hatched like a cut section on a drawing, with a clean outline.
  float cov = texture(uMask, uv).b;
  float wide = max(max(texture(uMask, uv + vec2(cell.x, 0.0) * 0.7).b, texture(uMask, uv - vec2(cell.x, 0.0) * 0.7).b),
    max(texture(uMask, uv + vec2(0.0, cell.y) * 0.7).b, texture(uMask, uv - vec2(0.0, cell.y) * 0.7).b));
  float inside = smoothstep(0.42, 0.58, cov);
  float edge = smoothstep(0.3, 0.5, max(cov, wide)) - smoothstep(0.55, 0.8, cov);
  float pitch = 7.0 * uV.w;
  float stripe = abs(fract((gl_FragCoord.x - gl_FragCoord.y) / pitch) - 0.5) * pitch;
  float hatch = 1.0 - smoothstep(0.45 * uV.w, 1.1 * uV.w, stripe);
  vec3 body = mix(uSolid, uLine, hatch * 0.5);
  col = mix(col, body, inside);
  col = mix(col, uLine, clamp(edge, 0.0, 1.0));
  o = vec4(col, 1.0);
}`;
