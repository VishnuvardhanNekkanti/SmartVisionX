import cv2
import numpy as np
from typing import Any


def load_camera_data(image_path: str) -> np.ndarray:
    """Load an image file and return RGB numpy array.

    Raises ValueError if the image cannot be loaded.
    """
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Could not load image from {image_path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def load_lidar_data(file_path: str) -> np.ndarray:
    """Simulated LiDAR data loader.

    Accepts a .npy file containing a 2D float array. Returns the array.
    """
    data = np.load(file_path)
    return data
