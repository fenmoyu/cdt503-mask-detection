const byId = id => document.getElementById(id);
const tabs = [byId("image-tab"), byId("camera-tab"), byId("results-tab")];
const ui = Object.fromEntries(['detector-panel','results-panel','viewer-title','controls-title','image-controls','camera-controls',
  'preview','empty','empty-title','empty-description','frame-size','stage','video','upload','sample','camera',
  'snapshot','live','confidence','cutoff','status','mask-count','nomask-count','average'].map(id => [id, byId(id)]));
const preview = ui.preview;
const ctx = preview.getContext("2d");
const input = document.createElement("canvas");
const size = 640;
input.width = input.height = size;
const raster = input.getContext("2d", { willReadFrequently: true });
const label = ["No mask", "Mask"];
const color = ["#b92f45", "#14796a"];
let mode = 0;
let epoch = 0;
let bitmap;
let stream;
let cameraPending = false;
let heldFrame = false;
let running = false;
let queued = false;
let taskId = 0;
let worker;
let pending;
let lastVideoTime = -1;

function setStatus(text, error = false) {
  if (ui.status.textContent !== text) ui.status.textContent = text;
  ui.status.classList.toggle("error", error);
}

function summary(boxes) {
  ui["mask-count"].textContent = boxes ? boxes.filter(box => box.cls === 1).length : "—";
  ui["nomask-count"].textContent = boxes ? boxes.filter(box => box.cls === 0).length : "—";
  ui.average.textContent = boxes?.length
    ? (100 * boxes.reduce((sum, box) => sum + box.score, 0) / boxes.length).toFixed(1) + "%"
    : "—";
}

function clearFrame() {
  preview.hidden = true;
  ui.empty.hidden = false;
  ui["frame-size"].textContent = "";
  summary(null);
}

function clearBitmap() {
  bitmap?.close();
  bitmap = undefined;
}

function stopCamera() {
  cameraPending = false;
  stream?.getTracks().forEach(track => track.stop());
  stream = undefined;
  ui.video.srcObject = null;
  ui.camera.textContent = "Start camera";
  ui.snapshot.disabled = ui.live.disabled = true;
  ui.live.checked = false;
  heldFrame = false;
}

function switchTab(index, focus = false) {
  if (index === mode) return;
  epoch += 1;
  queued = false;
  clearBitmap();
  stopCamera();
  clearFrame();
  mode = index;
  tabs.forEach((tab, i) => {
    tab.setAttribute("aria-selected", String(i === index));
    tab.tabIndex = i === index ? 0 : -1;
  });
  if (focus) tabs[index].focus();
  ui["results-panel"].hidden = index !== 2;
  ui["detector-panel"].hidden = index === 2;
  ui["detector-panel"].setAttribute("aria-labelledby", tabs[index].id);
  ui["image-controls"].hidden = index !== 0;
  ui["camera-controls"].hidden = index !== 1;
  ui["viewer-title"].textContent = index === 1 ? "Camera preview" : "Image preview";
  ui["controls-title"].textContent = index === 1 ? "Camera controls" : "Image controls";
  ui["empty-title"].textContent = index === 1 ? "Camera is off" : "Choose an image to get started";
  ui["empty-description"].textContent = index === 1 ? "Start the camera to capture a frame." : "Upload, drag and drop, or try the example.";
  setStatus(index === 1 ? "Start the camera, then take a snapshot or enable live detection." : "Choose an image or try the sample.");
}

tabs.forEach((tab, index) => {
  tab.addEventListener("click", () => switchTab(index));
  tab.addEventListener("keydown", event => {
    const moves = { ArrowRight: (index + 1) % tabs.length, ArrowLeft: (index + tabs.length - 1) % tabs.length,
      Home: 0, End: tabs.length - 1 };
    if (Object.hasOwn(moves, event.key)) {
      event.preventDefault();
      switchTab(moves[event.key], true);
    }
  });
});

function paint(source, width, height) {
  const fit = Math.min(1, 1536 / Math.max(width, height));
  const w = Math.max(1, Math.round(width * fit));
  const h = Math.max(1, Math.round(height * fit));
  if (preview.width !== w) preview.width = w;
  if (preview.height !== h) preview.height = h;
  ctx.drawImage(source, 0, 0, w, h);
  preview.hidden = false;
  ui.empty.hidden = true;
  ui["frame-size"].textContent = width + " × " + height;
}

function modelInput() {
  const { width, height } = preview;
  const scale = Math.min(size / width, size / height);
  const w = Math.round(width * scale), h = Math.round(height * scale);
  const left = Math.floor((size - w) / 2), top = Math.floor((size - h) / 2);
  raster.fillStyle = "#727272";
  raster.fillRect(0, 0, size, size);
  raster.drawImage(preview, left, top, w, h);
  const rgba = raster.getImageData(0, 0, size, size).data;
  const pixels = size * size;
  const rgb = new Float32Array(3 * pixels);
  for (let i = 0; i < pixels; i += 1) {
    rgb[i] = rgba[4 * i] / 255;
    rgb[i + pixels] = rgba[4 * i + 1] / 255;
    rgb[i + 2 * pixels] = rgba[4 * i + 2] / 255;
  }
  return { rgb, image: { width, height, left, top, scale } };
}

function annotate(boxes) {
  const fontSize = Math.max(12, Math.min(24, preview.width / 35));
  ctx.font = "600 " + fontSize + "px system-ui, sans-serif";
  ctx.lineWidth = Math.max(2, preview.width / 320);
  ctx.textBaseline = "middle";
  for (const box of boxes) {
    const text = label[box.cls] + " " + Math.round(box.score * 100) + "%";
    const width = ctx.measureText(text).width + 12;
    const x = Math.max(0, Math.min(box.x1, preview.width - width));
    const y = Math.max(0, box.y1 - fontSize - 6);
    ctx.strokeStyle = color[box.cls];
    ctx.fillStyle = color[box.cls];
    ctx.strokeRect(box.x1, box.y1, box.x2 - box.x1, box.y2 - box.y1);
    ctx.fillRect(x, y, width, fontSize + 6);
    ctx.fillStyle = "#fff";
    ctx.fillText(text, x + 6, y + (fontSize + 6) / 2);
  }
}

function startWorker() {
  if (worker) return;
  worker = new Worker(new URL("./detector-worker.js", import.meta.url));
  worker.onmessage = ({ data }) => {
    if (pending?.id !== data.id) return;
    if (data.progress !== undefined) {
      if (pending.epoch === epoch) setStatus(data.progress === 100 ? "Preparing the detector…" : "Downloading the model… " + data.progress + "%");
      return;
    }
    const job = pending;
    pending = undefined;
    if (data.error) job.reject(new Error(data.error));
    else job.resolve(data.boxes);
  };
  worker.onerror = () => {
    worker.terminate();
    worker = undefined;
    const job = pending;
    pending = undefined;
    job?.reject(new Error("The browser could not start the detector. Try reloading the page."));
  };
}

async function detect(source, width, height) {
  if (running || !width || !height) return;
  running = true;
  const requested = epoch;
  paint(source, width, height);
  const { rgb, image } = modelInput();
  if (mode === 0 || !ui.live.checked) setStatus("Detecting faces…");
  try {
    startWorker();
    const boxes = await new Promise((resolve, reject) => {
      const id = ++taskId;
      pending = { id, epoch: requested, resolve, reject };
      worker.postMessage({ id, rgb, threshold: Number(ui.confidence.value), image }, [rgb.buffer]);
    });
    if (requested !== epoch) return;
    annotate(boxes);
    summary(boxes);
    setStatus(boxes.length ? "Detection complete." : "No faces detected at this threshold.");
  } catch (error) {
    if (requested === epoch) {
      ui.live.checked = false;
      setStatus(error.message, true);
    }
  } finally {
    running = false;
    if (queued && mode === 0 && bitmap) {
      queued = false;
      detect(bitmap, bitmap.width, bitmap.height);
    }
  }
}

async function loadImage(load) {
  const requested = ++epoch;
  queued = false;
  clearBitmap();
  clearFrame();
  setStatus("Loading image…");
  try {
    const decoded = await createImageBitmap(await load());
    if (requested !== epoch || mode !== 0) {
      decoded.close();
      return;
    }
    bitmap = decoded;
    paint(bitmap, bitmap.width, bitmap.height);
    if (running) queued = true;
    else detect(bitmap, bitmap.width, bitmap.height);
  } catch {
    if (requested === epoch) setStatus("Could not read this image. Choose a JPG, PNG, or WebP file.", true);
  }
}

ui.upload.addEventListener("change", () => {
  const file = ui.upload.files[0];
  ui.upload.value = "";
  if (file) loadImage(() => file);
});
document.querySelector('label[for="upload"]').addEventListener("keydown", event => {
  if (event.key === "Enter" || event.key === " ") {
    event.preventDefault();
    ui.upload.click();
  }
});
ui.sample.addEventListener("click", () => loadImage(async () => {
  const response = await fetch("./sample.png");
  if (!response.ok) throw new Error("Sample unavailable");
  return response.blob();
}));
document.addEventListener("paste", event => {
  if (mode !== 0) return;
  const file = [...(event.clipboardData?.files || [])].find(file => file.type.startsWith("image/"));
  if (file) loadImage(() => file);
});
ui.stage.addEventListener("dragover", event => {
  if (mode !== 0) return;
  event.preventDefault();
  ui.stage.classList.add("is-dragging");
});
ui.stage.addEventListener("dragleave", () => ui.stage.classList.remove("is-dragging"));
ui.stage.addEventListener("drop", event => {
  if (mode !== 0) return;
  event.preventDefault();
  ui.stage.classList.remove("is-dragging");
  const file = event.dataTransfer.files[0];
  if (file) loadImage(() => file);
});

ui.confidence.addEventListener("input", () => {
  ui.cutoff.value = Math.round(100 * Number(ui.confidence.value)) + "%";
});
ui.confidence.addEventListener("change", () => {
  if (mode !== 0 || !bitmap) return;
  epoch += 1;
  if (running) queued = true;
  else detect(bitmap, bitmap.width, bitmap.height);
});

ui.camera.addEventListener("click", async () => {
  if (stream || cameraPending) {
    epoch += 1;
    stopCamera();
    clearFrame();
    setStatus("Camera stopped.");
    return;
  }
  const requested = ++epoch;
  if (!navigator.mediaDevices?.getUserMedia) {
    setStatus("Camera access requires a supported browser and a secure HTTPS page.", true);
    return;
  }
  cameraPending = true;
  ui.camera.textContent = "Cancel";
  setStatus("Waiting for camera permission…");
  try {
    const camera = await navigator.mediaDevices.getUserMedia({ audio: false, video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } } });
    if (requested !== epoch) {
      camera.getTracks().forEach(track => track.stop());
      return;
    }
    stream = camera;
    camera.getVideoTracks().forEach(track => track.addEventListener("ended", () => {
      if (stream !== camera) return;
      epoch += 1;
      stopCamera();
      clearFrame();
      setStatus("Camera disconnected.", true);
    }, { once: true }));
    cameraPending = false;
    ui.video.srcObject = stream;
    await ui.video.play();
    if (requested !== epoch) return;
    ui.camera.textContent = "Stop camera";
    ui.snapshot.disabled = ui.live.disabled = false;
    lastVideoTime = -1;
    setStatus("Camera ready. Detect a snapshot or enable live detection.");
    const frame = () => {
      if (!stream || mode !== 1 || requested !== epoch) return;
      const { videoWidth, videoHeight, currentTime, readyState } = ui.video;
      if (readyState >= 2 && currentTime !== lastVideoTime) {
        if (ui.live.checked && !running) {
          lastVideoTime = currentTime;
          detect(ui.video, videoWidth, videoHeight);
        } else if (!heldFrame && !running && !ui.live.checked) {
          lastVideoTime = currentTime;
          paint(ui.video, videoWidth, videoHeight);
        }
      }
      requestAnimationFrame(frame);
    };
    requestAnimationFrame(frame);
  } catch (error) {
    if (requested !== epoch) return;
    stopCamera();
    setStatus(error.name === "NotAllowedError" ? "Camera access was denied. You can still use image detection." : "Camera could not be started.", true);
  }
});
ui.snapshot.addEventListener("click", () => {
  if (!stream || running) return;
  ui.live.checked = false;
  heldFrame = true;
  detect(ui.video, ui.video.videoWidth, ui.video.videoHeight);
});
ui.live.addEventListener("change", () => {
  heldFrame = true;
  if (ui.live.checked && ui.confidence.value === "0.25") {
    ui.confidence.value = "0.45";
    ui.cutoff.value = "45%";
  }
  lastVideoTime = -1;
});
window.addEventListener("pagehide", () => {
  epoch += 1;
  stopCamera();
});
