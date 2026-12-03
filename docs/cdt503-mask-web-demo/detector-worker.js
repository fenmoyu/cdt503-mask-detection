/* global ort */
importScripts("./ort.wasm.min.js");

const BASE = new URL("./", self.location.href);
const GPU_RUNTIME = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.24.3/dist/";
const MODEL = new URL("mask-live-nano.onnx?v=cdb526095b6d", BASE);
const MODEL_BYTES = 12622232;
const CACHE = "cdt503-mask-web-demo-model";
const SIZE = 320;
const cpuThreads = self.crossOriginIsolated && typeof SharedArrayBuffer === "function" && navigator.hardwareConcurrency > 1
  ? Math.min(4, navigator.hardwareConcurrency)
  : 1;

ort.env.wasm.numThreads = cpuThreads;
ort.env.wasm.wasmPaths = BASE.href;

let weightsPromise;
let detectorPromise;
let gpuUnavailable = false;
let raster;

function modelStatus(status) {
  postMessage({ type: "model", status });
}

async function readModel() {
  let cache;
  try {
    cache = await caches.open(CACHE);
    const response = await cache.match(MODEL);
    if (response) {
      const bytes = new Uint8Array(await response.arrayBuffer());
      if (bytes.length === MODEL_BYTES) return bytes;
      await cache.delete(MODEL);
    }
  } catch {
    // The HTTP cache still applies if browser storage is unavailable.
  }

  modelStatus("Downloading model…");
  const response = await fetch(MODEL, { cache: "force-cache" });
  if (!response.ok) throw new Error("The model could not be downloaded. Try again.");
  const bytes = new Uint8Array(await response.arrayBuffer());
  if (bytes.length !== MODEL_BYTES) throw new Error("The model download is incomplete. Try again.");
  if (cache) await cache.put(MODEL, new Response(bytes)).catch(() => {});
  return bytes;
}

function modelFor() {
  weightsPromise ||= readModel().catch(error => {
    weightsPromise = undefined;
    throw error;
  });
  return weightsPromise;
}

async function createGpu(adapter, model) {
  const runtime = await import(GPU_RUNTIME + "ort.webgpu.min.mjs");
  runtime.env.webgpu.adapter = adapter;
  runtime.env.wasm.wasmPaths = GPU_RUNTIME;
  runtime.env.wasm.numThreads = cpuThreads;
  runtime.env.wasm.initTimeout = 15000;
  const session = await runtime.InferenceSession.create(model, { executionProviders: ["webgpu"] });
  return { session, Tensor: runtime.Tensor, engine: "WebGPU", gpu: true };
}

async function release(runtime) {
  if (runtime) await runtime.session.release().catch(error => console.warn("Detector cleanup failed.", error));
}

async function warm(runtime) {
  // Keep shader compilation and first-run setup out of the user's first detection.
  const output = await predict(runtime, new Float32Array(3 * SIZE * SIZE).fill(114 / 255));
  output.dispose();
  modelStatus("Model ready · " + runtime.engine);
  return runtime;
}

async function createDetector() {
  const model = await modelFor();
  modelStatus("Preparing model…");

  if (navigator.gpu && !gpuUnavailable) {
    let runtime;
    try {
      const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
      if (adapter && !adapter.info?.isFallbackAdapter) {
        runtime = await createGpu(adapter, model);
        return await warm(runtime);
      }
    } catch (error) {
      console.warn("WebGPU initialization failed.", error);
      await release(runtime);
    }
    gpuUnavailable = true;
  }

  if (cpuThreads < 2) {
    throw new Error("Detection requires WebGPU or multiple CPU threads. Open this page in a standalone Chrome or Edge window.");
  }
  const session = await ort.InferenceSession.create(model, { executionProviders: ["wasm"] });
  const runtime = { session, Tensor: ort.Tensor, engine: "CPU · " + cpuThreads + " threads" };
  try {
    return await warm(runtime);
  } catch (error) {
    await release(runtime);
    throw error;
  }
}

function detector() {
  detectorPromise ||= createDetector().catch(error => {
    detectorPromise = undefined;
    modelStatus("Detector unavailable");
    throw error;
  });
  return detectorPromise;
}

function modelInput(frame) {
  try {
    const width = frame.width, height = frame.height;
    const scale = Math.min(SIZE / width, SIZE / height);
    const w = Math.round(width * scale), h = Math.round(height * scale);
    const left = Math.floor((SIZE - w) / 2), top = Math.floor((SIZE - h) / 2);
    raster ||= new OffscreenCanvas(SIZE, SIZE).getContext("2d", { willReadFrequently: true });
    raster.fillStyle = "#727272";
    raster.fillRect(0, 0, SIZE, SIZE);
    raster.drawImage(frame, left, top, w, h);
    const rgba = raster.getImageData(0, 0, SIZE, SIZE).data;
    const pixels = SIZE * SIZE;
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

function decode(output, threshold, image) {
  const [batch, channels, count] = output.dims;
  if (batch !== 1 || channels !== 7 || !count) throw new Error("Unexpected output from the detector.");
  const data = output.data;
  const clip = (x, limit) => Math.max(0, Math.min(x, limit));
  const candidates = [];
  for (let i = 0; i < count; i += 1) {
    const noMask = Math.max(data[5 * count + i], data[6 * count + i]);
    const mask = data[4 * count + i];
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

async function predict(runtime, rgb) {
  const { session, Tensor } = runtime;
  const tensor = new Tensor("float32", rgb, [1, 3, SIZE, SIZE]);
  try {
    return (await session.run({ [session.inputNames[0]]: tensor }))[session.outputNames[0]];
  } finally {
    tensor.dispose();
  }
}

self.addEventListener("message", async ({ data: message }) => {
  if (message.type === "preload") {
    await detector().catch(() => {});
    return;
  }
  const { id, frame, threshold } = message;
  try {
    const { rgb, image } = modelInput(frame);
    let runtime = await detector();
    let output;
    try {
      output = await predict(runtime, rgb);
    } catch (error) {
      if (!runtime.gpu) throw error;
      console.warn("WebGPU inference failed.", error);
      gpuUnavailable = true;
      await release(runtime);
      detectorPromise = undefined;
      runtime = await detector();
      output = await predict(runtime, rgb);
    }
    try {
      postMessage({ id, boxes: decode(output, threshold, image), engine: runtime.engine,
        width: image.width, height: image.height });
    } finally {
      output.dispose();
    }
  } catch (error) {
    postMessage({ id, error: String(error.message || error) });
  }
});
