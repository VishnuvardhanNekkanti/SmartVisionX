import numpy as np
import cv2


def fuse_sensor_data(image_data: np.ndarray, lidar_data: np.ndarray) -> np.ndarray:
    """Fuse image (H,W,3) with LiDAR depth map (H',W') into a 3-channel image.

    Strategy:
    - Normalize LiDAR to 0..255
    - Resize LiDAR to match image HxW
    - Stack as an extra channel by blending with image brightness
    - Return uint8 image suitable for model.predict
    """
    if image_data.ndim < 2:
        raise ValueError("image_data must be an image array")

    h, w = image_data.shape[:2]
    # Normalize lidar
    lidar_min = float(lidar_data.min())
    # numpy 2.x removed the ndarray.ptp() method; use np.ptp for compatibility
    lidar_ptp = float(np.ptp(lidar_data))
    if lidar_ptp == 0:
        lidar_normalized = np.zeros_like(lidar_data, dtype=np.float32)
    else:
        lidar_normalized = (lidar_data - lidar_min) / (lidar_ptp)
    # Resize lidar to image shape
    lidar_resized = cv2.resize(lidar_normalized.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    lidar_ch = (lidar_resized * 255.0).astype(np.uint8)

    # Convert image to uint8 if needed
    img_u8 = image_data.astype(np.uint8) if image_data.dtype != np.uint8 else image_data

    # Simple fusion: blend lidar channel into the green channel for visual/ML signal
    fused = img_u8.copy()
    # Blend: 70% image green + 30% lidar
    if fused.ndim == 3 and fused.shape[2] >= 3:
        fused[:, :, 1] = (0.7 * fused[:, :, 1].astype(np.float32) + 0.3 * lidar_ch.astype(np.float32)).clip(0, 255).astype(np.uint8)
    else:
        # For grayscale images, stack channels
        fused = np.dstack([img_u8, lidar_ch, lidar_ch])

    return fused
