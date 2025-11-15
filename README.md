# SmartVisionX

Multi-Data Federated Perception demo (image + LiDAR) with YOLOv8 and Flower (FLWR).

This repository is a simplified demo that runs on macOS with CPU only.

Contents
- `main.py` — fuse synthetic LiDAR + camera image and run YOLOv8 detection.
- `client.py` — a minimal Flower client wrapping the YOLO model (simulated local training).
- `server.py` — start a Flower federated server for a few rounds.
- `utils/data_loader.py` — helpers to load camera images and LiDAR (.npy) files.
- `utils/fusion.py` — simple sensor fusion method.
- `requirements.txt` — pip dependencies.

Getting started (macOS, zsh)

1) Create and activate a Python venv (recommended)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

2) Download a YOLOv8 weight (ultralytics will auto-download if missing):
- Optionally place `yolov8n.pt` in the project root to avoid auto-download.

3) Add a sample image `sample_image.jpg` and optionally a LiDAR numpy file `sample_lidar.npy`.
   - To create a dummy lidar file: `python -c "import numpy as np; np.save('sample_lidar.npy', np.random.rand(480,640))"`

4) Run inference (single-machine):

```bash
python main.py
```

5) Run federated demo (separate terminals):

Terminal 1 (server):
```bash
python server.py
```

Terminal 2 (client):
```bash
python client.py
```

Notes and caveats
- This is a simplified educational demo. The Flower client implementation simulates training and evaluation. Do not use as-is for production federated learning.
- On macOS CPU, model loading may take a while if weights need to be downloaded.
- If you prefer headless operation (no GUI), swap `opencv-python` for `opencv-python-headless` and adapt `main.py` to save annotated images instead of calling `cv2.imshow`.

License: MIT-style for demo purposes.
