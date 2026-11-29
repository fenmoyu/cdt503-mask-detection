"""Train a small YOLOv8n run and prepare a validation image for browser comparison."""

import argparse
import json
import shutil
from pathlib import Path

from PIL import Image
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "prepared" / "yolo"
WEB = ROOT / "dist"
SIZE = 320
CONFIDENCE = 0.25
CLASSES = ("with_mask", "without_mask", "mask_weared_incorrect")


def train(epochs, batch, name):
    model = YOLO(ROOT / "weights" / "yolov8n.pt")
    model.train(
        data=str(DATA / "data.yaml"),
        project=str(ROOT / "runs"),
        name=name,
        device=0,
        imgsz=SIZE,
        epochs=epochs,
        batch=batch,
        workers=0,
        amp=False,
        optimizer="AdamW",
        lr0=0.001,
        warmup_epochs=0,
        nbs=batch,
        mosaic=0,
        seed=503,
        plots=False,
    )
    checkpoint = Path(model.trainer.best)
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    return checkpoint


def predict(model, image):
    result = model.predict(
        source=image, imgsz=SIZE, rect=False, conf=CONFIDENCE, iou=0.45, max_det=1, device="cpu", verbose=False
    )[0]
    if not len(result.boxes):
        return None
    box = result.boxes[0]
    return {"classId": int(box.cls.item()), "confidence": box.conf.item(), "box": box.xyxy[0].tolist()}


def overlap(a, b):
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return intersection / (area_a + area_b - intersection)


def select_sample(model):
    for source in sorted((DATA / "images" / "val").glob("*.png")):
        labels = (DATA / "labels" / "val" / f"{source.stem}.txt").read_text(encoding="ascii").splitlines()
        if len(labels) != 1:
            continue
        class_id, cx, cy, w, h = map(float, labels[0].split())
        with Image.open(source) as original:
            rgb = original.convert("RGB")
        width, height = rgb.size
        if min(w * width, h * height) < 40:
            continue
        expected = ((cx - w / 2) * width, (cy - h / 2) * height, (cx + w / 2) * width, (cy + h / 2) * height)
        detection = predict(model, rgb)
        if detection is None or detection["classId"] != int(class_id):
            continue
        iou = overlap(detection["box"], expected)
        if detection["confidence"] >= 0.45 and iou >= 0.60:
            return source.name, rgb, detection, iou
    raise RuntimeError("The checkpoint did not find a qualifying single-face validation image")


def export_and_prepare(checkpoint):
    model = YOLO(checkpoint)
    names = tuple(model.names[index] for index in range(len(model.names)))
    if names != CLASSES:
        raise ValueError(f"Unexpected model classes: {names}")

    # Export before predicting, whose fused layers are specific to the PyTorch predictor.
    onnx_path = Path(model.export(
        format="onnx", imgsz=SIZE, dynamic=False, nms=False, simplify=False, opset=17, device="cpu",
    ))
    source, rgb, prediction, iou = select_sample(YOLO(checkpoint))
    ort_prediction = predict(YOLO(onnx_path, task="detect"), rgb)
    if ort_prediction is None or ort_prediction["classId"] != prediction["classId"]:
        raise RuntimeError("Python ONNX inference did not match the PyTorch class")
    delta = max(abs(a - b) for a, b in zip(prediction["box"], ort_prediction["box"], strict=True))
    if delta > 1 or abs(prediction["confidence"] - ort_prediction["confidence"]) > 0.02:
        raise RuntimeError(f"Python ONNX inference disagreed with PyTorch: {ort_prediction}")

    WEB.mkdir(exist_ok=True)
    rgb.save(WEB / "sample.png")
    shutil.copy2(onnx_path, WEB / "model.onnx")
    record = {
        "source": source,
        "size": list(rgb.size),
        "classes": list(CLASSES),
        "pytorch": prediction,
        "pythonOnnx": ort_prediction,
        "annotationIoU": iou,
    }
    report = checkpoint.with_name("validation_comparison.json")
    report.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2), flush=True)
    print(f"Checkpoint: {checkpoint}\nONNX: {onnx_path}\nPython comparison: {report}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--name", default="mask-smoke")
    parser.add_argument("--checkpoint", type=Path, help="Export and prepare a fixture from an existing checkpoint")
    args = parser.parse_args()
    checkpoint = args.checkpoint.resolve(strict=True) if args.checkpoint else train(args.epochs, args.batch, args.name)
    if args.checkpoint is None:
        print(f"Training checkpoint: {checkpoint}", flush=True)
    export_and_prepare(checkpoint)


if __name__ == "__main__":
    main()
