# CDT503 Face Mask Detection

A single-person web demo for detecting correctly worn, absent, and incorrectly worn face masks. It supports a webcam, an included sample, and local images. The browser runs the ONNX model with ONNX Runtime Web and keeps the input frames on the device.

## Run locally

Run this command from the repository root, then open http://localhost:8765 in a browser.

    python -m http.server 8765 --directory docs --bind 127.0.0.1

The GitHub Pages publishing source is the main branch and the /docs folder. The WebAssembly files are included with the site.

## Model and reproducibility

The released model is the YOLOv8n checkpoint selected on the validation split after a 40-epoch experiment. It accepts RGB input at 320 by 320 pixels. The web confidence threshold is 0.30, selected on validation.

Install CUDA PyTorch and torchvision from the official PyTorch index, then install requirements.txt. Download the Make ML Face Mask Detection dataset ZIP from Kaggle to data/source/face-mask-detection.zip. Save the official pretrained YOLOv8n checkpoint to weights/yolov8n.pt.

    python prepare_data.py
    python -c "from run_smoke import train; train(40, 8, 'mask-formal')"
    python run_smoke.py --checkpoint runs/mask-formal/weights/best.pt

The model export script creates dist/model.onnx. The Pages release stores the exported model under docs/model.onnx.

## Credits and licenses

The dataset and the included sample come from [Make ML Face Mask Detection via Kaggle](https://www.kaggle.com/andrewmvd/face-mask-detection?select=images), listed as CC0.

The YOLOv8n-based demonstration is distributed under the [GNU Affero General Public License v3.0](LICENSE). The bundled ONNX Runtime Web 1.24.3 files are available under the [Microsoft MIT license](docs/vendor/ort/LICENSE).
