import numpy as np
import cv2

# Create a simple synthetic image (640x480) with colored rectangles like vehicles
h, w = 480, 640
img = np.full((h, w, 3), 200, dtype=np.uint8)  # light gray background
# Draw a few rectangles (cars)
cv2.rectangle(img, (120, 300), (220, 360), (0, 0, 255), -1)  # red car
cv2.rectangle(img, (300, 250), (420, 330), (0, 255, 0), -1)  # green car
cv2.rectangle(img, (480, 320), (580, 370), (255, 0, 0), -1)  # blue car
cv2.putText(img, 'SmartVisionX sample', (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (50,50,50), 2)
cv2.imwrite('sample_image.jpg', cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

# Create a synthetic LiDAR depth map with higher values under the 'cars'
lidar = np.random.rand(h, w).astype('float32') * 0.2
lidar[300:360, 120:220] += 0.8
lidar[250:330, 300:420] += 0.8
lidar[320:370, 480:580] += 0.8
np.save('sample_lidar.npy', lidar)
print('Created sample_image.jpg and sample_lidar.npy')
