from ultralytics import YOLO
import cv2
from utils.data_loader import load_camera_data
from utils.fusion import fuse_sensor_data
import numpy as np
import os


MODEL_WEIGHTS = "yolov8n.pt"
SAMPLE_IMAGE = "sample_image.jpg"
SAMPLE_LIDAR = "sample_lidar.npy"


def main():
    # Check model weight presence (ultralytics will download automatically if missing)
    print("Loading model (this may download weights if not present)...")
    model = YOLO(MODEL_WEIGHTS)

    # Load a sample image
    if not os.path.exists(SAMPLE_IMAGE):
        print(f"Warning: {SAMPLE_IMAGE} not found. Please add a sample image to run detection.")
        return

    image = load_camera_data(SAMPLE_IMAGE)

    # Load or simulate LiDAR
    if os.path.exists(SAMPLE_LIDAR):
        lidar_data = np.load(SAMPLE_LIDAR)
    else:
        print("No LiDAR .npy found; simulating LiDAR as random depth map.")
        lidar_data = np.random.rand(image.shape[0], image.shape[1]).astype(np.float32)

    fused_data = fuse_sensor_data(image, lidar_data)

    # Run detection
    print("Running detection...")
    results = model.predict(source=fused_data, conf=0.5)

    # Visualize first result
    if len(results) > 0:
        annotated = results[0].plot()
        # Convert RGB -> BGR for OpenCV
        annotated_bgr = cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR)
        cv2.imshow("SmartVisionX - Vehicle Detection", annotated_bgr)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    else:
        print("No results returned from model.predict")


if __name__ == "__main__":
    main()
