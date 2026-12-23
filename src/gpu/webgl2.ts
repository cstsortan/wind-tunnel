import type { StepParams } from '../sim/lattice';
import { RAMP_ROWS } from './backend';
import type { Backend, DrawParams, Look } from './backend';
import { DISPLAY, DYE, FORCE_COLUMNS, FORCE_ROWS, FORCE_SUM, MACRO, STEP, VERTEX } from './glsl';

interface Target {
  fbo: WebGLFramebuffer;
  tex: WebGLTexture[];
  w: number;
  h: number;
}

/**
 * The simulation as WebGL2 render-to-texture passes. Runs anywhere WebGL2 can
 * render to float textures, which includes iPhones without WebGPU.
 */
export function createWebGL2(canvas: HTMLCanvasElement, look: Look): Backend {
  const context = canvas.getContext('webgl2', { alpha: false, antialias: false, depth: false, stencil: false, powerPreference: 'high-performance' });
  if (!context) throw new Error('WebGL2 is not available');
  const gl = context;
  // Full floats when the device can render to them, half floats otherwise.
  const full = !!gl.getExtension('EXT_color_buffer_float');
  if (!full && !gl.getExtension('EXT_color_buffer_half_float')) throw new Error('This device cannot render to float textures');
  const rgba = full ? gl.RGBA32F : gl.RGBA16F;
  const red = full ? gl.R32F : gl.R16F;

  const vertex = shader(gl.VERTEX_SHADER, VERTEX);
  const programs = {
    step: program(STEP),
    macro: program(MACRO),
    dye: program(DYE),
    display: program(DISPLAY),
    forceRows: program(FORCE_ROWS),
    forceSum: program(FORCE_SUM),
  };
  const ramps = texture(gl.RGBA8, 256, RAMP_ROWS, gl.LINEAR);
  gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, 256, RAMP_ROWS, gl.RGBA, gl.UNSIGNED_BYTE, look.ramps);

  let w = 0, h = 0;
  let state: Target[] = [];
  let dye: Target[] = [];
  let macro: Target, forceRows: Target, forceSum: Target, mask: WebGLTexture;
  let owned: (WebGLTexture | WebGLFramebuffer)[] = [];
  const pbo = gl.createBuffer()!;
  gl.bindBuffer(gl.PIXEL_PACK_BUFFER, pbo);
  gl.bufferData(gl.PIXEL_PACK_BUFFER, FORCE_COLUMNS * 16, gl.STREAM_READ);
  gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
  let pending = false;
  let lost = false;

  const backend: Backend = {
    kind: 'webgl2',
    detail: full ? 'WebGL2, 32-bit floats' : 'WebGL2, 16-bit floats',
    onLost: null,

    resize(nw, nh, dyeScale) {
      for (const item of owned) item instanceof WebGLTexture ? gl.deleteTexture(item) : gl.deleteFramebuffer(item);
      owned = [];
      w = nw;
      h = nh;
      const stateTarget = () => target(w, h, [rgba, rgba, red], gl.NEAREST);
      state = [stateTarget(), stateTarget()];
      macro = target(w, h, [gl.RGBA16F], gl.LINEAR);
      dye = [0, 1].map(() => target(w * dyeScale, h * dyeScale, [gl.RGBA16F], gl.LINEAR));
      forceRows = target(FORCE_COLUMNS, h, [rgba], gl.NEAREST);
      forceSum = target(FORCE_COLUMNS, 1, [rgba], gl.NEAREST);
      mask = texture(gl.RGBA8, w, h, gl.LINEAR);
      owned.push(mask);
    },

    setMask(data) {
      gl.bindTexture(gl.TEXTURE_2D, mask);
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, data);
    },

    setState(g) {
      const n = w * h;
      const packed = new Float32Array(n * 4);
      for (let t = 0; t < 2; t++) {
        for (let cell = 0; cell < n; cell++) for (let c = 0; c < 4; c++) packed[cell * 4 + c] = g[(t * 4 + c) * n + cell];
        gl.bindTexture(gl.TEXTURE_2D, state[0].tex[t]);
        gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, w, h, gl.RGBA, gl.FLOAT, packed);
      }
      gl.bindTexture(gl.TEXTURE_2D, state[0].tex[2]);
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, w, h, gl.RED, gl.FLOAT, g.subarray(8 * n, 9 * n));
    },

    async readState() {
      const n = w * h;
      const g = new Float32Array(9 * n);
      const packed = new Float32Array(n * 4);
      gl.bindFramebuffer(gl.FRAMEBUFFER, state[0].fbo);
      for (let t = 0; t < 3; t++) {
        gl.readBuffer(gl.COLOR_ATTACHMENT0 + t);
        gl.readPixels(0, 0, w, h, gl.RGBA, gl.FLOAT, packed);
        for (let cell = 0; cell < n; cell++) for (let c = 0; c < (t < 2 ? 4 : 1); c++) g[(t * 4 + c) * n + cell] = packed[cell * 4 + c];
      }
      gl.readBuffer(gl.COLOR_ATTACHMENT0);
      return g;
    },

    step(n, p: StepParams) {
      gl.useProgram(programs.step.id);
      gl.uniform4f(programs.step.at('uP'), p.uIn, p.tau0, p.smag, p.sponge);
      gl.viewport(0, 0, w, h);
      for (let k = 0; k < n; k++) {
        bind(programs.step, { uG0: state[0].tex[0], uG1: state[0].tex[1], uG2: state[0].tex[2], uMask: mask });
        gl.bindFramebuffer(gl.FRAMEBUFFER, state[1].fbo);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
        state.reverse();
      }
    },

    draw(p: DrawParams) {
      const cells = { uG0: state[0].tex[0], uG1: state[0].tex[1], uG2: state[0].tex[2], uMask: mask };
      pass(programs.macro, macro, cells);

      gl.useProgram(programs.dye.id);
      // One smoke line roughly every 11 cells. Smoke thins out as it travels: about a quarter is gone after one tunnel length.
      gl.uniform4f(programs.dye.at('uA'), Math.max(0, p.steps), p.travel, Math.round(h / 11), p.steps < 0 ? 0 : Math.exp((-0.3 * p.uIn * p.steps) / w));
      pass(programs.dye, dye[1], { uDye: dye[0].tex[0], uMacro: macro.tex[0], uMask: mask, uRamps: ramps });
      dye.reverse();

      gl.useProgram(programs.display.id);
      gl.uniform4f(programs.display.at('uV'), p.view, p.uIn, canvas.width / w, canvas.width / Math.max(1, canvas.clientWidth));
      gl.uniform3fv(programs.display.at('uPaper'), look.background);
      gl.uniform3fv(programs.display.at('uSolid'), look.solid);
      gl.uniform3fv(programs.display.at('uLine'), look.rim);
      pass(programs.display, null, { uDye: dye[0].tex[0], uMacro: macro.tex[0], uMask: mask, uRamps: ramps });
    },

    async readForces() {
      if (pending || lost) return null;
      pending = true;
      pass(programs.forceRows, forceRows, { uG0: state[0].tex[0], uG1: state[0].tex[1], uG2: state[0].tex[2], uMask: mask });
      pass(programs.forceSum, forceSum, { uRows: forceRows.tex[0] });
      // Read through a pixel buffer and wait for the GPU, so the frame never stalls.
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, pbo);
      gl.readPixels(0, 0, FORCE_COLUMNS, 1, gl.RGBA, gl.FLOAT, 0);
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
      const sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0)!;
      gl.flush();
      try {
        for (;;) {
          const status = gl.clientWaitSync(sync, 0, 0);
          if (status === gl.WAIT_FAILED || lost) return null;
          if (status !== gl.TIMEOUT_EXPIRED) break;
          await new Promise((done) => setTimeout(done, 4));
        }
        const pixels = new Float32Array(FORCE_COLUMNS * 4);
        gl.bindBuffer(gl.PIXEL_PACK_BUFFER, pbo);
        gl.getBufferSubData(gl.PIXEL_PACK_BUFFER, 0, pixels);
        gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
        const out = new Float32Array(FORCE_COLUMNS * 2);
        for (let k = 0; k < FORCE_COLUMNS; k++) {
          out[k * 2] = pixels[k * 4];
          out[k * 2 + 1] = pixels[k * 4 + 1];
        }
        return out;
      } finally {
        gl.deleteSync(sync);
        pending = false;
      }
    },

    destroy() {
      canvas.removeEventListener('webglcontextlost', onLost);
      gl.getExtension('WEBGL_lose_context')?.loseContext();
    },
  };

  const onLost = (event: Event) => {
    event.preventDefault();
    lost = true;
    backend.onLost?.();
  };
  canvas.addEventListener('webglcontextlost', onLost);
  return backend;

  // --- helpers ---

  function shader(type: number, source: string): WebGLShader {
    const s = gl.createShader(type)!;
    gl.shaderSource(s, source);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS) && !gl.isContextLost()) throw new Error(`Shader: ${gl.getShaderInfoLog(s)}`);
    return s;
  }

  function program(fragment: string) {
    const id = gl.createProgram()!;
    gl.attachShader(id, vertex);
    gl.attachShader(id, shader(gl.FRAGMENT_SHADER, fragment));
    gl.linkProgram(id);
    if (!gl.getProgramParameter(id, gl.LINK_STATUS) && !gl.isContextLost()) throw new Error(`Program: ${gl.getProgramInfoLog(id)}`);
    const cache = new Map<string, WebGLUniformLocation | null>();
    const at = (name: string) => {
      if (!cache.has(name)) cache.set(name, gl.getUniformLocation(id, name));
      return cache.get(name)!;
    };
    return { id, at };
  }

  function texture(format: number, tw: number, th: number, filter: number): WebGLTexture {
    const tex = gl.createTexture()!;
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texStorage2D(gl.TEXTURE_2D, 1, format, tw, th);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    return tex;
  }

  /** Textures to render into, cleared to zero. */
  function target(tw: number, th: number, formats: number[], filter: number): Target {
    const fbo = gl.createFramebuffer()!;
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    const tex = formats.map((format, k) => {
      const t = texture(format, tw, th, filter);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0 + k, gl.TEXTURE_2D, t, 0);
      return t;
    });
    gl.drawBuffers(formats.map((_, k) => gl.COLOR_ATTACHMENT0 + k));
    if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE && !gl.isContextLost()) throw new Error('This device cannot render to float textures');
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    owned.push(fbo, ...tex);
    return { fbo, tex, w: tw, h: th };
  }

  function bind(prog: ReturnType<typeof program>, textures: Record<string, WebGLTexture>): void {
    let unit = 0;
    for (const [name, tex] of Object.entries(textures)) {
      gl.activeTexture(gl.TEXTURE0 + unit);
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.uniform1i(prog.at(name), unit++);
    }
  }

  /** Run a fragment shader over a whole target (or the canvas). */
  function pass(prog: ReturnType<typeof program>, to: Target | null, textures: Record<string, WebGLTexture>): void {
    gl.useProgram(prog.id);
    bind(prog, textures);
    gl.bindFramebuffer(gl.FRAMEBUFFER, to ? to.fbo : null);
    gl.viewport(0, 0, to ? to.w : canvas.width, to ? to.h : canvas.height);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }
}
