import numpy as np
import cv2

def open_camera(index=0, width=None, height=None):
    cap = cv2.VideoCapture(index)
    if width:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    if height:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    if not cap.isOpened():
        raise IOError(f"Camera {index} could not be opened")
    return cap


def grab(cap, flush=3):
    """Read a fresh frame (drop a few buffered ones after the robot moved)."""
    for _ in range(flush):
        cap.grab()
    ok, frame = cap.read()
    if not ok:
        raise IOError("Camera read failed")
    return cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)

def _to_gray(frame):
    """Accept either a BGR or an already-grayscale frame."""
    if frame.ndim == 3:
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return frame