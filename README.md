# CDT503 Face Mask Detection

A single-person web demo for detecting correctly worn, absent, and incorrectly worn face masks. It supports a webcam, an included sample, and local images. The browser runs the ONNX model with ONNX Runtime Web and keeps the input frames on the device.

## Run locally

Run this command from the repository root, then open http://localhost:8765 in a browser.

    python -m http.server 8765 --directory docs --bind 127.0.0.1

The GitHub Pages publishing source is the main branch and the /docs folder. The WebAssembly files are included with the site.

## Model and reproducibility

The Pages model starts from the original 40-epoch YOLOv8n detector and uses a validation-selected blend of 85% fine-tuned and 15% original weights. Fine-tuning ran for 10 epochs with 235 additional photographs of unmasked smiles and hands partly or fully covering the mouth or nose. The model accepts 320 × 320 RGB input and uses a confidence threshold of 0.30.

Install CUDA PyTorch and torchvision from the official PyTorch index, then install requirements.txt. Download the Make ML Face Mask Detection dataset ZIP from Kaggle to data/source/face-mask-detection.zip. Save the official pretrained YOLOv8n checkpoint to weights/yolov8n.pt.

    python prepare_data.py
    python -c "from run_smoke import train; train(40, 8, 'mask-formal')"
    python run_smoke.py --checkpoint runs/mask-formal/weights/best.pt

These commands reproduce the original detector. The Pages release stores the updated export under `docs/model.onnx`.

On 118 held-out photographs, wear-status false positives fell from 14 to 0 for 56 smiles and from 18 to 0 for 62 hand occlusions. The updated model made no detection on one hand-occlusion photograph. The original test split’s mAP50–95 rose from 0.444 to 0.459. These measurements used still photographs.

## Credits and licenses

The original mask dataset and the included sample come from [Make ML Face Mask Detection via Kaggle](https://www.kaggle.com/andrewmvd/face-mask-detection?select=images), listed as CC0.

Fine-tuning used [The MPLab GENKI Database, GENKI-4K Subset](https://mplab.ucsd.edu/398/) from UC San Diego and [Caltech Occluded Faces in the Wild (COFW)](https://data.caltech.edu/records/bc0bf-nc666) by Xavier Burgos-Artizzu, Pietro Perona, and Piotr Dollár.

The YOLOv8n-based demonstration is distributed under the [GNU Affero General Public License v3.0](LICENSE). The bundled ONNX Runtime Web 1.24.3 files are available under the [Microsoft MIT license](docs/vendor/ort/LICENSE).
