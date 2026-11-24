import numpy as np
import cv2
import robotics

#img = cv2.imread('test_images/mnms_test_img_17cm.png')

cap = robotics.basic_opencv.open_camera(2)
img = robotics.basic_opencv.grab(cap)

calib = np.load('calibration/camera_calib.npz')
K = calib['K']
dist = calib['dist']

T = np.eye(4)
T[:3, :3] = np.diag([1.0, -1.0, -1.0])
T[:3, 3] = [0.0, 0.0, 0.17*1000]


(detections, mask) = robotics.detect_red_mnms(img)


detections = detections[:,0:2]


detections_world = robotics.coordinate_transformations.img_to_world(detections, K, dist, T, 5)

for i, w in zip(detections, detections_world):
    print(f"Image: {i} \t\t World: {w}")


cv2.imshow('frame', mask)
cv2.waitKey(5000)


print(np.shape(detections))