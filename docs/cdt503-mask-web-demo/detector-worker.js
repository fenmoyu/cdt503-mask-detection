/* global ort */
importScripts("./ort.wasm.min.js");

const BASE = new URL("./", self.location.href);
const GPU_RUNTIME = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.24.3/dist/";
const LIVE_SIZE = 320;
const STILL_SIZE = 640;
const cpuThreads = self.crossOriginIsolated && typeof SharedArrayBuffer === "function" && navigator.hardwareConcurrency > 1
  ? Math.min(4, navigator.hardwareConcurrency)
  : 1;

ort.env.wasm.numThreads = cpuThreads;
ort.env.wasm.wasmPaths = BASE.href;

let weightsPromise;
let liveModelPromise;
let active;
let gpuUnavailable = false;
let raster;

async function readBytes(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error("A required model file could not be downloaded.");
  return new Uint8Array(await response.arrayBuffer());
}

async function downloadWeights(id) {
  const response = await fetch(new URL("manifest.json", BASE));
  if (!response.ok) throw new Error("The model manifest could not be loaded.");
  const manifest = await response.json();
  if (manifest.input !== STILL_SIZE || !Array.isArray(manifest.parts) ||
      !Number.isSafeInteger(manifest.bytes) || manifest.bytes < 1) throw new Error("The model manifest is invalid.");

  const model = new Uint8Array(manifest.bytes);
  let offset = 0;
  for (const part of manifest.parts) {
    if (!/^mask-v8x\.\d{2}\.bin$/.test(part.file)) throw new Error("A model file name is invalid.");
    const contents = await readBytes(new URL(part.file, BASE));
    if (contents.byteLength !== part.bytes) throw new Error("A model file is incomplete.");
    model.set(contents, offset);
    offset += contents.byteLength;
    postMessage({ id, progress: Math.round(100 * offset / model.length) });
  }
  if (offset !== model.length) throw new Error("The model download is incomplete.");
  return model;
}

async function liveGpu(adapter) {
  const [model, runtime] = await Promise.all([
    liveModelFor(),
    import(GPU_RUNTIME + "ort.webgpu.min.mjs"),
  ]);
  runtime.env.webgpu.adapter = adapter;
  runtime.env.wasm.wasmPaths = GPU_RUNTIME;
  runtime.env.wasm.numThreads = cpuThreads;
  runtime.env.wasm.initTimeout = 15000;
  const session = await runtime.InferenceSession.create(model, {
    executionProviders: ["webgpu"],
  });
  return { session, Tensor: runtime.Tensor, engine: "YOLOv8n · WebGPU", gpu: true, live: true, compact: true };
}

function weightsFor(id) {
  weightsPromise ||= downloadWeights(id).catch(error => {
    weightsPromise = undefined;
    throw error;
  });
  return weightsPromise;
}

function liveModelFor() {
  liveModelPromise ||= readBytes(new URL("mask-live-nano.onnx", BASE)).catch(error => {
    liveModelPromise = undefined;
    throw error;
  });
  return liveModelPromise;
}

async function sessionFor(live, id) {
  if (active?.live === live) return active;
  if (active) {
    const previous = active;
    active = undefined;
    await previous.session.release();
  }

  if (live && navigator.gpu && !gpuUnavailable) {
    try {
      const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
      if (adapter && !adapter.info?.isFallbackAdapter) {
        active = await liveGpu(adapter);
        return active;
      }
    } catch (error) {
      console.warn("WebGPU initialization failed.", error);
    }
    gpuUnavailable = true;
  }

  if (live && cpuThreads < 2) {
    throw new Error("Live detection requires WebGPU or multiple CPU threads. Open the page in Chrome or Edge, or use Detect snapshot.");
  }

  const model = live ? await liveModelFor() : await weightsFor(id);
  const session = await ort.InferenceSession.create(model, { executionProviders: ["wasm"] });
  const engine = (live ? "YOLOv8n" : "YOLOv8x") + " · CPU · " + cpuThreads + " threads";
  active = { session, Tensor: ort.Tensor, engine, live, compact: live };
  return active;
}

function liveInput(frame) {
  try {
    const width = frame.width, height = frame.height;
    const scale = Math.min(LIVE_SIZE / width, LIVE_SIZE / height);
    const w = Math.round(width * scale), h = Math.round(height * scale);
    const left = Math.floor((LIVE_SIZE - w) / 2), top = Math.floor((LIVE_SIZE - h) / 2);
    raster ||= new OffscreenCanvas(LIVE_SIZE, LIVE_SIZE).getContext("2d", { willReadFrequently: true });
    raster.fillStyle = "#727272";
    raster.fillRect(0, 0, LIVE_SIZE, LIVE_SIZE);
    raster.drawImage(frame, left, top, w, h);
    const rgba = raster.getImageData(0, 0, LIVE_SIZE, LIVE_SIZE).data;
    const pixels = LIVE_SIZE * LIVE_SIZE;
    const rgb = new Float32Array(3 * pixels);
    for (let i = 0; i < pixels; i += 1) {
      rgb[i] = rgba[4 * i] / 255;
      rgb[i + pixels] = rgba[4 * i + 1] / 255;
      rgb[i + 2 * pixels] = rgba[4 * i + 2] / 255;
    }
    return { rgb, image: { width, height, left, top, scale } };
  } finally {
    frame.close();
  }
}

function iou(a, b) {
  const x = Math.max(0, Math.min(a.x2, b.x2) - Math.max(a.x1, b.x1));
  const y = Math.max(0, Math.min(a.y2, b.y2) - Math.max(a.y1, b.y1));
  const area = box => (box.x2 - box.x1) * (box.y2 - box.y1);
  return (x * y) / (area(a) + area(b) - x * y);
}

function decode(output, threshold, image, compact) {
  const [batch, channels, count] = output.dims;
  if (batch !== 1 || channels !== (compact ? 7 : 6) || !count) throw new Error("Unexpected output from the detector.");
  const data = output.data;
  const clip = (x, limit) => Math.max(0, Math.min(x, limit));
  const candidates = [];
  for (let i = 0; i < count; i += 1) {
    const noMask = compact ? Math.max(data[5 * count + i], data[6 * count + i]) : data[4 * count + i];
    const mask = data[(compact ? 4 : 5) * count + i];
    const score = Math.max(noMask, mask);
    if (!(score > threshold)) continue;
    const [x, y, w, h] = [data[i], data[count + i], data[2 * count + i], data[3 * count + i]];
    const x1 = clip((x - w / 2 - image.left) / image.scale, image.width);
    const y1 = clip((y - h / 2 - image.top) / image.scale, image.height);
    const x2 = clip((x + w / 2 - image.left) / image.scale, image.width);
    const y2 = clip((y + h / 2 - image.top) / image.scale, image.height);
    if (x2 > x1 && y2 > y1) candidates.push({ x1, y1, x2, y2, score, cls: mask > noMask ? 1 : 0 });
  }
  candidates.sort((a, b) => b.score - a.score);
  const kept = [];
  for (const box of candidates) {
    if (kept.some(other => box.cls === other.cls && iou(box, other) > 0.7)) continue;
    kept.push(box);
    if (kept.length === 300) break;
  }
  return kept;
}

async function predict(runtime, rgb, size) {
  const { session, Tensor } = runtime;
  const tensor = new Tensor("float32", rgb, [1, 3, size, size]);
  try {
    return (await session.run({ [session.inputNames[0]]: tensor }))[session.outputNames[0]];
  } finally {
    tensor.dispose();
  }
}

self.addEventListener("message", async ({ data: message }) => {
  const { id, live, frame, threshold } = message;
  try {
    const { rgb, image } = live ? liveInput(frame) : message;
    const size = live ? LIVE_SIZE : STILL_SIZE;
    let runtime = await sessionFor(live, id);
    let output;
    try {
      output = await predict(runtime, rgb, size);
    } catch (error) {
      if (!runtime.gpu) throw error;
      gpuUnavailable = true;
      active = undefined;
      await runtime.session.release();
      console.warn("WebGPU inference failed.", error);
      runtime = await sessionFor(live, id);
      output = await predict(runtime, rgb, size);
    }
    try {
      postMessage({ id, boxes: decode(output, threshold, image, runtime.compact), engine: runtime.engine,
        compact: runtime.compact,
        width: image.width, height: image.height });
    } finally {
      output.dispose();
    }
  } catch (error) {
    postMessage({ id, error: String(error.message || error) });
  }
});
