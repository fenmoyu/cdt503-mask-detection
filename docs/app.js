"use strict";

const SIZE = 320;
const PIXELS = SIZE * SIZE;
const MIN_CONFIDENCE = 0.30;
const MODEL_URL = "./model.onnx?v=cdb526095b6d";
const LABELS = ["正确佩戴", "未佩戴", "佩戴不规范"];
const COLORS = ["#9dbc76", "#e18777", "#e8be73"];
const RESULT_STATES = ["correct", "without", "improper"];

const preview = document.querySelector("#preview");
const graphics = preview.getContext("2d");
const placeholder = document.querySelector("#placeholder");
const cameraButton = document.querySelector("#camera");
const video = document.createElement("video");
video.muted = true;
video.playsInline = true;
const modelCanvas = document.createElement("canvas");
modelCanvas.width = SIZE;
modelCanvas.height = SIZE;
const preprocessing = modelCanvas.getContext("2d", { willReadFrequently: true });
const status = document.querySelector("#status");
const resultStrip = document.querySelector("#result-strip");
const category = document.querySelector("#category");
const confidence = document.querySelector("#confidence");
const coordinates = document.querySelector("#box");

let sessionPromise;
let inferenceQueue = Promise.resolve();
let inputVersion = 0;
let cameraActive = false;
let cameraStream;

function modelSession() {
  if (!sessionPromise) {
    if (!window.ort) throw new Error("ONNX Runtime Web 加载失败");
    window.ort.env.wasm.numThreads = 1;
    window.ort.env.wasm.wasmPaths = new URL("./vendor/ort/", document.baseURI).href;
    sessionPromise = window.ort.InferenceSession.create(MODEL_URL, { executionProviders: ["wasm"] })
      .catch((error) => {
        sessionPromise = undefined;
        throw error;
      });
  }
  return sessionPromise;
}

function prepareInput(width, height) {
  const gain = Math.min(SIZE / width, SIZE / height);
  const resizedWidth = Math.round(width * gain);
  const resizedHeight = Math.round(height * gain);
  const left = Math.floor((SIZE - resizedWidth) / 2);
  const top = Math.floor((SIZE - resizedHeight) / 2);
  preprocessing.fillStyle = "rgb(114, 114, 114)";
  preprocessing.fillRect(0, 0, SIZE, SIZE);
  preprocessing.imageSmoothingQuality = "low";
  preprocessing.drawImage(preview, left, top, resizedWidth, resizedHeight);

  const rgba = preprocessing.getImageData(0, 0, SIZE, SIZE).data;
  const rgb = new Float32Array(3 * PIXELS);
  for (let index = 0; index < PIXELS; index += 1) {
    rgb[index] = rgba[index * 4] / 255;
    rgb[PIXELS + index] = rgba[index * 4 + 1] / 255;
    rgb[PIXELS * 2 + index] = rgba[index * 4 + 2] / 255;
  }
  return { rgb, gain, left, top };
}

function decode(tensor, { gain, left, top }, width, height) {
  const [batch, channels, count] = tensor.dims;
  if (batch !== 1 || channels !== 4 + LABELS.length || count <= 0) {
    throw new Error(`模型输出形状不匹配 (${tensor.dims.join(", ")})`);
  }
  const data = tensor.data;
  let bestIndex = -1;
  let classId;
  let score = MIN_CONFIDENCE;
  for (let index = 0; index < count; index += 1) {
    for (let label = 0; label < LABELS.length; label += 1) {
      const candidate = data[(4 + label) * count + index];
      if (candidate > score) {
        bestIndex = index;
        classId = label;
        score = candidate;
      }
    }
  }
  if (bestIndex === -1) return null;

  const clip = (value, limit) => Math.max(0, Math.min(value, limit));
  const cx = data[bestIndex];
  const cy = data[count + bestIndex];
  const halfWidth = data[count * 2 + bestIndex] / 2;
  const halfHeight = data[count * 3 + bestIndex] / 2;
  const box = [
    clip((cx - halfWidth - left) / gain, width),
    clip((cy - halfHeight - top) / gain, height),
    clip((cx + halfWidth - left) / gain, width),
    clip((cy + halfHeight - top) / gain, height),
  ];
  return { classId, score, box };
}

function report(detection, emptyLabel = "未检出人脸") {
  resultStrip.dataset.state = detection ? RESULT_STATES[detection.classId] : "idle";
  category.textContent = detection ? LABELS[detection.classId] : emptyLabel;
  confidence.textContent = detection ? `${(detection.score * 100).toFixed(2)}%` : "—";
  coordinates.textContent = detection ? detection.box.map((coordinate) => coordinate.toFixed(2)).join(", ") : "—";
}

function drawBox(detection) {
  const [left, top, right, bottom] = detection.box;
  graphics.lineWidth = Math.max(1.5, preview.width / 400);
  graphics.strokeStyle = COLORS[detection.classId];
  graphics.strokeRect(left, top, right - left, bottom - top);
}

async function analyze(source, width, height, version) {
  if (preview.width !== width || preview.height !== height) {
    preview.width = width;
    preview.height = height;
  }
  graphics.clearRect(0, 0, width, height);
  graphics.drawImage(source, 0, 0, width, height);
  preview.hidden = false;
  placeholder.hidden = true;

  const input = prepareInput(width, height);
  const task = inferenceQueue.then(async () => {
    if (version !== inputVersion) return null;
    const session = await modelSession();
    if (version !== inputVersion) return null;
    const tensor = new window.ort.Tensor("float32", input.rgb, [1, 3, SIZE, SIZE]);
    const result = await session.run({ [session.inputNames[0]]: tensor });
    return decode(result[session.outputNames[0]], input, width, height);
  });
  inferenceQueue = task.catch(() => {});
  const detection = await task;
  if (version !== inputVersion) return;
  if (detection) drawBox(detection);
  report(detection);
}

function stopCamera() {
  inputVersion += 1;
  cameraStream?.getTracks().forEach((track) => track.stop());
  cameraStream = undefined;
  video.srcObject = null;
  cameraActive = false;
  cameraButton.textContent = "启动摄像头";
}

function resetPreview(message) {
  preview.hidden = true;
  placeholder.hidden = false;
  report(null, "待检测");
  status.textContent = message;
}

async function runImage(getBlob, completeMessage) {
  stopCamera();
  const version = inputVersion;
  report(null, "正在检测");
  status.textContent = "正在加载图片和模型…";
  let image;
  try {
    image = await createImageBitmap(await getBlob());
    if (version !== inputVersion) return;
    await analyze(image, image.width, image.height, version);
    if (version === inputVersion) status.textContent = completeMessage;
  } catch (error) {
    if (version !== inputVersion) return;
    report(null, "检测失败");
    status.textContent = `检测失败 (${error.message})`;
  } finally {
    image?.close();
  }
}

async function startCamera() {
  stopCamera();
  const version = inputVersion;
  cameraActive = true;
  cameraButton.textContent = "停止摄像头";
  resetPreview("等待摄像头授权…");
  try {
    if (!navigator.mediaDevices?.getUserMedia) throw new Error("请通过 localhost 或 HTTPS 打开网页");
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" },
      audio: false,
    });
    if (version !== inputVersion) {
      stream.getTracks().forEach((track) => track.stop());
      return;
    }
    cameraStream = stream;
    for (const track of stream.getVideoTracks()) {
      track.addEventListener("ended", () => {
        if (version !== inputVersion) return;
        stopCamera();
        resetPreview("摄像头已断开");
      }, { once: true });
    }
    video.srcObject = stream;
    await video.play();
    if (version !== inputVersion) return;
    status.textContent = "摄像头已启动，正在检测…";
    let lastFrame = -1;
    const frame = async () => {
      if (version !== inputVersion) return;
      try {
        if (video.readyState >= 2 && video.currentTime !== lastFrame) {
          lastFrame = video.currentTime;
          await analyze(video, video.videoWidth, video.videoHeight, version);
        }
        if (version === inputVersion) requestAnimationFrame(frame);
      } catch (error) {
        if (version !== inputVersion) return;
        stopCamera();
        resetPreview(`实时检测失败 (${error.message})`);
      }
    };
    requestAnimationFrame(frame);
  } catch (error) {
    if (version !== inputVersion) return;
    stopCamera();
    const reason = error.name === "NotAllowedError" ? "浏览器未授权摄像头" : error.message;
    resetPreview(`无法启动摄像头 (${reason})`);
  }
}

document.querySelector("#sample").addEventListener("click", () => {
  runImage(async () => {
    const response = await fetch("./sample.png");
    if (!response.ok) throw new Error("验证样图尚未生成");
    return response.blob();
  }, "验证样图检测完成");
});

document.querySelector("#upload").addEventListener("change", (event) => {
  const file = event.target.files[0];
  if (file) runImage(() => file, "本地图片检测完成");
  event.target.value = "";
});

cameraButton.addEventListener("click", () => {
  if (cameraActive) {
    stopCamera();
    resetPreview("摄像头已停止");
  } else {
    startCamera();
  }
});

window.addEventListener("pagehide", stopCamera);
