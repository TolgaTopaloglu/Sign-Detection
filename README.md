# Sign Detection with YOLO11

This project is a deep learning-based object detection system that detects traffic and street signs using a model trained with Ultralytics YOLO11. The model was trained on a dataset imported from Roboflow containing 9,794 images across 26 classes. The trained model is used in Python for inference on images to identify and localize signs using bounding box predictions. The main goal of this project is to demonstrate a real-world application of object detection using a custom-trained dataset.

## Objectives
- Train a custom object detection model for sign recognition.
- Detect signs in static images.
- Visualize bounding boxes on detected objects.
- Run inference using a trained YOLO model.
- Build a simple and efficient Python-based pipeline.

## Dataset
- **Name:** TabelaTanıma(12.07.2026)
- **Source:** [Roboflow Universe](https://universe.roboflow.com/deneme-o9iiw/tabelatanima-12-07-2026-4q8ys/dataset/1) (version 1)
- **Size:** 9,794 images, 26 classes
- **Format:** YOLO
- **License:** CC BY 4.0

## Training

The model was fine-tuned from the pretrained `yolo11s.pt` on Google Colab (GPU) with Ultralytics 8.4.92 (training run of 12.07.2026).

```python
from ultralytics import YOLO

model = YOLO("yolo11s.pt")

results = model.train(
    data="data.yaml",
    epochs=100,
    imgsz=1024,
    batch=32,
    device=0,
    workers=8,
    patience=20,
    fliplr=0.0,
    flipud=0.0,
    degrees=0.0,
    seed=42,
)
```

| Parameter | Value | Why |
|---|---|---|
| Base model | `yolo11s` | Good balance between speed and accuracy |
| `imgsz` | 1024 | Signs are often small in the frame; a larger input helps detect them |
| `epochs` / `patience` | 100 / 20 | Upper limit on epochs; early stopping if validation metrics stop improving for 20 epochs |
| `batch` | 32 | |
| `fliplr` | 0.0 | Horizontal flipping is disabled: mirroring changes a sign's meaning (e.g. "no left turn" ↔ "no right turn") and reverses text |
| `flipud`, `degrees` | 0.0 | No vertical flips or rotations; signs appear upright in real scenes |
| `seed` | 42 | Reproducibility |

## Results

The training ran for 44 of the 100 planned epochs. The weights in `TabelaTanıma.pt` come from epoch 44, which is also the epoch with the best validation fitness (mAP50-95). Validation metrics stored in the checkpoint:

| Metric | Value |
|---|---|
| Precision | 0.907 |
| Recall | 0.926 |
| mAP50 | 0.943 |
| mAP50-95 | 0.740 |

![Precision, recall and mAP per epoch](results/metrics.png)

![Train and validation losses per epoch](results/losses.png)

## Usage

The model is also available on Hugging Face: [TolgaTopaloglu/TabelaTanima](https://huggingface.co/TolgaTopaloglu/TabelaTanima) (smaller file, optimizer state removed).

```python
from ultralytics import YOLO

model = YOLO("TabelaTanıma.pt")
model.predict("image.jpg", imgsz=1024, save=True)
```

Or download it from Hugging Face:

```python
from huggingface_hub import hf_hub_download
from ultralytics import YOLO

path = hf_hub_download("TolgaTopaloglu/TabelaTanima", "TabelaTanıma.pt")
model = YOLO(path)
model.predict("image.jpg", imgsz=1024, save=True)
```

## Files

| File | Description |
|---|---|
| `TabelaTanıma.pt` | Trained weights (12.07.2026 run, epoch 44; includes optimizer state, ~54 MB) |
| `results/*.png` | Training curves of this run |
| `Çıktı*.png/jpg` | Sample detection outputs |
| `requirements.txt` | Python dependencies |
