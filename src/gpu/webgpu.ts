import { MAX_OBJECTS } from '../sim/lattice';
import type { StepParams } from '../sim/lattice';
import { RAMP_ROWS } from './backend';
import type { Backend, DrawParams, Look } from './backend';
import { DISPLAY, DYE, FORCE, FORCE_SUM, MACRO, STEP } from './wgsl';

/**
 * The simulation as WebGPU compute shaders, with render passes for the picture.
 * Resolves to null when the browser has no usable WebGPU.
 */
export async function createWebGPU(canvas: HTMLCanvasElement, look: Look): Promise<Backend | null> {
  const adapter = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
  const device = await adapter?.requestDevice();
  const context = canvas.getContext('webgpu');
  if (!device || !context) return null;
  const format = navigator.gpu.getPreferredCanvasFormat();
  context.configure({ device, format, alphaMode: 'opaque' });
  device.addEventListener('uncapturederror', (event) => console.error('WebGPU:', event.error.message));

  const module = (code: string) => device.createShaderModule({ code });
  const compute = (code: string, entryPoint: string) => device.createComputePipeline({ layout: 'auto', compute: { module: module(code), entryPoint } });
  const render = (code: string, target: GPUTextureFormat) => {
    const m = module(code);
    return device.createRenderPipeline({ layout: 'auto', vertex: { module: m, entryPoint: 'vs' }, fragment: { module: m, entryPoint: 'fs', targets: [{ format: target }] } });
  };
  const pipelines = {
    step: compute(STEP, 'main'),
    forceRows: compute(FORCE, 'perRow'),
    forceSum: compute(FORCE_SUM, 'main'),
    macro: render(MACRO, 'rgba16float'),
    dye: render(DYE, 'rgba16float'),
    display: render(DISPLAY, format),
  };
  const sampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear' });
  const uniform = (size: number) => device.createBuffer({ size, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const stepParams = uniform(32);
  const dyeParams = uniform(16);
  const lookParams = uniform(64);
  const ramps = device.createTexture({ size: [256, RAMP_ROWS], format: 'rgba8unorm', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
  device.queue.writeTexture({ texture: ramps }, look.ramps, { bytesPerRow: 256 * 4 }, [256, RAMP_ROWS]);
  const totals = device.createBuffer({ size: MAX_OBJECTS * 8, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  const totalsOut = device.createBuffer({ size: MAX_OBJECTS * 8, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });

  let w = 0, h = 0;
  let state: GPUBuffer[] = [];
  let rows: GPUBuffer, mask: GPUTexture, macro: GPUTexture;
  let dye: GPUTexture[] = [];
  let stepGroups: GPUBindGroup[] = [], macroGroups: GPUBindGroup[] = [], rowGroups: GPUBindGroup[] = [], dyeGroups: GPUBindGroup[] = [], showGroups: GPUBindGroup[] = [];
  let sumGroup: GPUBindGroup;
  let owned: (GPUBuffer | GPUTexture)[] = [];
  let pending = false;
  let dead = false;

  const group = (pipeline: GPUComputePipeline | GPURenderPipeline, resources: (GPUBuffer | GPUTexture | GPUSampler)[]) =>
    device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: resources.map((r, binding) => ({ binding, resource: r instanceof GPUBuffer ? { buffer: r } : r instanceof GPUTexture ? r.createView() : r })),
    });

  /** Run a fragment shader over a whole texture (or the canvas). */
  const paint = (encoder: GPUCommandEncoder, pipeline: GPURenderPipeline, bindings: GPUBindGroup, view: GPUTextureView) => {
    const pass = encoder.beginRenderPass({ colorAttachments: [{ view, loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 0] }] });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindings);
    pass.draw(3);
    pass.end();
  };

  const backend: Backend = {
    kind: 'webgpu',
    detail: 'WebGPU compute, 32-bit floats',
    onLost: null,

    resize(nw, nh, dyeScale) {
      for (const item of owned) item.destroy();
      w = nw;
      h = nh;
      const storage = (size: number) => device.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
      const canvasLike = (tw: number, th: number) =>
        device.createTexture({ size: [tw, th], format: 'rgba16float', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
      state = [storage(w * h * 36), storage(w * h * 36)];
      rows = storage(h * MAX_OBJECTS * 8);
      mask = device.createTexture({ size: [w, h], format: 'rgba8unorm', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
      macro = canvasLike(w, h);
      dye = [canvasLike(w * dyeScale, h * dyeScale), canvasLike(w * dyeScale, h * dyeScale)];
      owned = [...state, rows, mask, macro, ...dye];
      // Index k of each list reads from state[k] / dye[k].
      stepGroups = [0, 1].map((k) => group(pipelines.step, [stepParams, state[k], state[1 - k], mask]));
      macroGroups = [0, 1].map((k) => group(pipelines.macro, [stepParams, state[k]]));
      rowGroups = [0, 1].map((k) => group(pipelines.forceRows, [stepParams, state[k], mask, rows]));
      sumGroup = group(pipelines.forceSum, [stepParams, rows, totals]);
      dyeGroups = [0, 1].map((k) => group(pipelines.dye, [dyeParams, sampler, dye[k], macro, mask, ramps]));
      showGroups = [0, 1].map((k) => group(pipelines.display, [lookParams, sampler, dye[k], macro, mask, ramps]));
      device.queue.writeBuffer(stepParams, 16, new Uint32Array([w, h]));
    },

    setMask(data) {
      device.queue.writeTexture({ texture: mask }, data, { bytesPerRow: w * 4 }, [w, h]);
    },

    setState(g) {
      device.queue.writeBuffer(state[0], 0, g);
    },

    async readState() {
      const out = device.createBuffer({ size: w * h * 36, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      const encoder = device.createCommandEncoder();
      encoder.copyBufferToBuffer(state[0], 0, out, 0, w * h * 36);
      device.queue.submit([encoder.finish()]);
      await out.mapAsync(GPUMapMode.READ);
      const g = new Float32Array(out.getMappedRange().slice(0));
      out.destroy();
      return g;
    },

    step(n, p: StepParams) {
      device.queue.writeBuffer(stepParams, 0, new Float32Array([p.uIn, p.tau0, p.smag, p.sponge]));
      const encoder = device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipelines.step);
      for (let k = 0; k < n; k++) {
        pass.setBindGroup(0, stepGroups[0]);
        pass.dispatchWorkgroups(Math.ceil(w / 8), Math.ceil(h / 8));
        state.reverse();
        for (const list of [stepGroups, macroGroups, rowGroups]) list.reverse();
      }
      pass.end();
      device.queue.submit([encoder.finish()]);
    },

    draw(p: DrawParams) {
      // One smoke line roughly every 11 cells. Smoke thins out as it travels: about a quarter is gone after one tunnel length.
      device.queue.writeBuffer(dyeParams, 0, new Float32Array([Math.max(0, p.steps), p.travel, Math.round(h / 11), p.steps < 0 ? 0 : Math.exp((-0.3 * p.uIn * p.steps) / w)]));
      const ratio = canvas.width / Math.max(1, canvas.clientWidth);
      device.queue.writeBuffer(lookParams, 0, new Float32Array([p.view, p.uIn, canvas.width / w, ratio, ...look.background, 1, ...look.solid, 1, ...look.rim, 1]));
      const encoder = device.createCommandEncoder();
      paint(encoder, pipelines.macro, macroGroups[0], macro.createView());
      paint(encoder, pipelines.dye, dyeGroups[0], dye[1].createView());
      dye.reverse();
      for (const list of [dyeGroups, showGroups]) list.reverse();
      paint(encoder, pipelines.display, showGroups[0], context.getCurrentTexture().createView());
      device.queue.submit([encoder.finish()]);
    },

    async readForces() {
      if (pending || dead) return null;
      pending = true;
      try {
        const encoder = device.createCommandEncoder();
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipelines.forceRows);
        pass.setBindGroup(0, rowGroups[0]);
        pass.dispatchWorkgroups(1, Math.ceil(h / 8));
        pass.setPipeline(pipelines.forceSum);
        pass.setBindGroup(0, sumGroup);
        pass.dispatchWorkgroups(1);
        pass.end();
        encoder.copyBufferToBuffer(totals, 0, totalsOut, 0, MAX_OBJECTS * 8);
        device.queue.submit([encoder.finish()]);
        await totalsOut.mapAsync(GPUMapMode.READ);
        const out = new Float32Array(totalsOut.getMappedRange().slice(0));
        totalsOut.unmap();
        return out;
      } catch {
        return null; // device lost mid-read
      } finally {
        pending = false;
      }
    },

    destroy() {
      dead = true;
      device.destroy();
    },
  };

  device.lost.then((info) => {
    dead = true;
    if (info.reason !== 'destroyed') backend.onLost?.();
  });
  return backend;
}
