// A scoped service worker supplies isolation headers on static hosts.
async function prepareWasmThreads() {
  if (crossOriginIsolated || !navigator.serviceWorker) return;
  const script = new URL("./threading.js", import.meta.url);
  const flag = script.pathname + ":reloaded";
  try {
    if (sessionStorage.getItem(flag)) return;
    await navigator.serviceWorker.register(script);
    if (navigator.serviceWorker.controller?.scriptURL !== script.href) {
      await new Promise(resolve => {
        const finish = () => {
          clearTimeout(timeout);
          navigator.serviceWorker.removeEventListener("controllerchange", finish);
          resolve();
        };
        const timeout = setTimeout(finish, 1800);
        navigator.serviceWorker.addEventListener("controllerchange", finish);
        if (navigator.serviceWorker.controller) finish();
      });
    }
    if (navigator.serviceWorker.controller?.scriptURL === script.href) {
      sessionStorage.setItem(flag, "1");
      location.reload();
    }
  } catch {
    // Image and snapshot detection still work without isolation.
  }
}

await prepareWasmThreads();

const byId = id => document.getElementById(id);
const tabs = [byId("image-tab"), byId("camera-tab"), byId("results-tab")];
const ui = Object.fromEntries(['detector-panel','results-panel','viewer-title','controls-title','image-controls','camera-controls',
  'preview','empty','empty-title','empty-description','frame-size','stage','video','overlay','upload','sample','camera',
  'snapshot','live','confidence','cutoff','status','mask-count','nomask-count','nomask-label','average'].map(id => [id, byId(id)]));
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
let snapshotQueued = false;
let videoFrame;
let liveTiming = 0;
let liveFrames = 0;
let nextLiveStatus = 0;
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

function summary(boxes, compact = false) {
  ui["nomask-label"].textContent = compact ? "No proper mask" : "No mask";
  ui["mask-count"].textContent = boxes ? boxes.filter(box => box.cls === 1).length : "—";
  ui["nomask-count"].textContent = boxes ? boxes.filter(box => box.cls === 0).length : "—";
  ui.average.textContent = boxes?.length
    ? (100 * boxes.reduce((sum, box) => sum + box.score, 0) / boxes.length).toFixed(1) + "%"
    : "—";
}

function clearFrame() {
  preview.hidden = ui.video.hidden = ui.overlay.hidden = true;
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
  cancelLiveFrame();
  snapshotQueued = false;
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
  ui.video.hidden = ui.overlay.hidden = true;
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

function annotate(canvas, boxes, compact) {
  const context = canvas.getContext("2d");
  if (canvas === ui.overlay) context.clearRect(0, 0, canvas.width, canvas.height);
  const fontSize = Math.max(12, Math.min(24, canvas.width / 35));
  context.font = "600 " + fontSize + "px system-ui, sans-serif";
  context.lineWidth = Math.max(2, canvas.width / 320);
  context.textBaseline = "middle";
  for (const box of boxes) {
    const category = compact && box.cls === 0 ? "No proper mask" : label[box.cls];
    const text = category + " " + Math.round(box.score * 100) + "%";
    const width = context.measureText(text).width + 12;
    const x = Math.max(0, Math.min(box.x1, canvas.width - width));
    const y = Math.max(0, box.y1 - fontSize - 6);
    context.strokeStyle = color[box.cls];
    context.fillStyle = color[box.cls];
    context.strokeRect(box.x1, box.y1, box.x2 - box.x1, box.y2 - box.y1);
    context.fillRect(x, y, width, fontSize + 6);
    context.fillStyle = "#fff";
    context.fillText(text, x + 6, y + (fontSize + 6) / 2);
  }
}

function showCameraVideo() {
  preview.hidden = ui.empty.hidden = true;
  ui.video.hidden = false;
  ui.overlay.hidden = !ui.live.checked;
  ui.overlay.width = ui.video.videoWidth;
  ui.overlay.height = ui.video.videoHeight;
  ui["frame-size"].textContent = ui.video.videoWidth + " × " + ui.video.videoHeight;
}

function cancelLiveFrame() {
  if (!videoFrame) return;
  videoFrame.cancel(videoFrame.id);
  videoFrame = undefined;
}

function scheduleLiveFrame() {
  if (videoFrame || running || !stream || mode !== 1 || !ui.live.checked) return;

  const step = () => {
    videoFrame = undefined;
    if (running || !stream || mode !== 1 || !ui.live.checked) return;
    const { currentTime, readyState, videoWidth, videoHeight } = ui.video;
    if (readyState < 2 || currentTime === lastVideoTime) {
      scheduleLiveFrame();
      return;
    }
    lastVideoTime = currentTime;
    void detect(ui.video, videoWidth, videoHeight, true);
  };

  if (ui.video.requestVideoFrameCallback) {
    videoFrame = { id: ui.video.requestVideoFrameCallback(step), cancel: id => ui.video.cancelVideoFrameCallback(id) };
  } else {
    videoFrame = { id: requestAnimationFrame(step), cancel: cancelAnimationFrame };
  }
}

function startWorker() {
  if (worker) return;
  worker = new Worker(new URL("./detector-worker.js?v=live4", import.meta.url));
  worker.onmessage = ({ data }) => {
    if (pending?.id !== data.id) return;
    if (data.progress !== undefined) {
      if (pending.epoch === epoch) setStatus(data.progress === 100 ? "Preparing the detector…" : "Downloading the model… " + data.progress + "%");
      return;
    }
    const job = pending;
    pending = undefined;
    if (data.error) job.reject(new Error(data.error));
    else job.resolve(data);
  };
  worker.onerror = () => {
    worker.terminate();
    worker = undefined;
    const job = pending;
    pending = undefined;
    job?.reject(new Error("The browser could not start the detector. Try reloading the page."));
  };
}

async function detect(source, width, height, live = false) {
  if (running || !width || !height) return;
  running = true;
  const requested = epoch;
  const began = performance.now();
  let frame;
  try {
    if (live) {
      frame = await createImageBitmap(source);
      if (requested !== epoch) return;
    } else {
      paint(source, width, height);
      setStatus("Detecting faces…");
    }
    const input = live ? { frame } : modelInput();
    startWorker();
    const result = await new Promise((resolve, reject) => {
      const id = ++taskId;
      pending = { id, epoch: requested, resolve, reject };
      worker.postMessage({ id, live, threshold: Number(ui.confidence.value), ...input }, [live ? frame : input.rgb.buffer]);
      frame = undefined;
    });
    if (requested !== epoch) return;
    if (live && (ui.overlay.width !== result.width || ui.overlay.height !== result.height)) showCameraVideo();
    annotate(live ? ui.overlay : preview, result.boxes, result.compact);
    summary(result.boxes, result.compact);
    if (live) {
      const now = performance.now();
      liveFrames += 1;
      if (liveFrames === 1) {
        setStatus("Live detection · " + result.engine);
      } else {
        const span = now - began;
        liveTiming = liveTiming ? liveTiming * 0.8 + span * 0.2 : span;
        if (now >= nextLiveStatus) {
          setStatus("Live detection · " + result.engine + " · " + (1000 / liveTiming).toFixed(1) + " detections/s");
          nextLiveStatus = now + 1100;
        }
      }
    } else {
      setStatus(result.boxes.length ? "Detection complete." : "No faces detected at this threshold.");
    }
  } catch (error) {
    if (requested === epoch) {
      if (live) {
        ui.live.checked = false;
        showCameraVideo();
        summary(null);
      }
      setStatus(error.message, true);
    }
  } finally {
    frame?.close();
    running = false;
    if (queued && mode === 0 && bitmap) {
      queued = false;
      void detect(bitmap, bitmap.width, bitmap.height);
    } else if (snapshotQueued && mode === 1 && stream) {
      snapshotQueued = false;
      void detect(ui.video, ui.video.videoWidth, ui.video.videoHeight);
    } else {
      scheduleLiveFrame();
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
    showCameraVideo();
    setStatus("Camera ready. Detect a snapshot or enable live detection.");
  } catch (error) {
    if (requested !== epoch) return;
    stopCamera();
    setStatus(error.name === "NotAllowedError" ? "Camera access was denied. You can still use image detection." : "Camera could not be started.", true);
  }
});
ui.snapshot.addEventListener("click", () => {
  if (!stream) return;
  epoch += 1;
  ui.live.checked = false;
  cancelLiveFrame();
  if (running) {
    snapshotQueued = true;
    setStatus("Preparing snapshot…");
  } else {
    void detect(ui.video, ui.video.videoWidth, ui.video.videoHeight);
  }
});

ui.live.addEventListener("change", () => {
  if (!stream) return;
  epoch += 1;
  snapshotQueued = false;
  cancelLiveFrame();
  showCameraVideo();
  summary(null);
  if (ui.live.checked) {
    liveTiming = liveFrames = nextLiveStatus = 0;
    lastVideoTime = -1;
    setStatus("Starting live detection…");
    scheduleLiveFrame();
  } else {
    setStatus("Camera ready. Detect a snapshot or enable live detection.");
  }
});

window.addEventListener("pagehide", () => {
  epoch += 1;
  stopCamera();
});
