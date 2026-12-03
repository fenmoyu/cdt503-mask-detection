/* global ort */
importScripts("./ort.wasm.min.js");
ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = new URL("./", self.location.href).href;

let sessionPromise;
const manifestURL = new URL("./manifest.json", self.location.href);

async function readSession(id) {
  const response = await fetch(manifestURL);
  if (!response.ok) throw new Error("The model manifest could not be loaded.");
  const manifest = await response.json();
  if (manifest.input !== 640 || !Array.isArray(manifest.parts) || manifest.bytes < 1) throw new Error("The model manifest is invalid.");
  const model = new Uint8Array(manifest.bytes);
  let offset = 0;
  for (const part of manifest.parts) {
    if (!/^mask-v8x\.\d{2}\.bin$/.test(part.file)) throw new Error("A model file name is invalid.");
    const partResponse = await fetch(new URL(part.file, manifestURL));
    if (!partResponse.ok) throw new Error("A model file could not be downloaded.");
    const contents = new Uint8Array(await partResponse.arrayBuffer());
    if (contents.byteLength !== part.bytes) throw new Error("A model file is incomplete.");
    model.set(contents, offset);
    offset += contents.byteLength;
    postMessage({ id, progress: Math.round(100 * offset / model.length) });
  }
  if (offset !== model.length) throw new Error("The model download is incomplete.");
  return ort.InferenceSession.create(model, { executionProviders: ["wasm"] });
}

function session(id) {
  if (!sessionPromise) {
    sessionPromise = readSession(id).catch(error => {
      sessionPromise = null;
      throw error;
    });
  }
  return sessionPromise;
}

function iou(a, b) {
  const x = Math.max(0, Math.min(a.x2, b.x2) - Math.max(a.x1, b.x1));
  const y = Math.max(0, Math.min(a.y2, b.y2) - Math.max(a.y1, b.y1));
  const area = box => (box.x2 - box.x1) * (box.y2 - box.y1);
  return (x * y) / (area(a) + area(b) - x * y);
}

function decode(output, threshold, image) {
  const [batch, channels, count] = output.dims;
  if (batch !== 1 || channels !== 6 || !count) throw new Error("Unexpected output from the detector.");
  const data = output.data;
  const clip = (x, limit) => Math.max(0, Math.min(x, limit));
  const candidates = [];
  for (let i = 0; i < count; i += 1) {
    const noMask = data[4 * count + i];
    const mask = data[5 * count + i];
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

self.addEventListener("message", async ({ data: message }) => {
  const { id, rgb, threshold, image } = message;
  try {
    const model = await session(id);
    const outputs = await model.run({ [model.inputNames[0]]: new ort.Tensor("float32", rgb, [1, 3, 640, 640]) });
    postMessage({ id, boxes: decode(outputs[model.outputNames[0]], threshold, image) });
  } catch (error) {
    postMessage({ id, error: String(error.message || error) });
  }
});
