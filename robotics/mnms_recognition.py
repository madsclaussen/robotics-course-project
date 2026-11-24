import numpy as np
import cv2


# ---------------- Detection ----------------
def detect_red_mnms(frame,
                    red_hue_max=17, red_hue_wrap=230, sat_min=150, val_min=60,
                    min_radius=12, max_radius=28,
                    hough_p1=100, hough_p2=12, min_dist=25,
                    refine_centroid=True):
    """Find red M&Ms in a BGR frame.
    Hue limits are HSV_FULL (0-255); red wraps past 0, so hue 0..red_hue_max
    and red_hue_wrap..255 both count as red.
    Returns (detections, mask):
        detections : (N, 3) float32 array of [u, v, r] in pixels
        mask       : cleaned binary red mask (uint8, 0/255), useful for debugging
    """
    if frame is None or frame.ndim != 3:
        raise ValueError("detect_red_mnms needs a BGR colour frame (red can't be found in grayscale)")
    if min_dist is None:
        min_dist = 1.5 * min_radius                      # M&Ms can't overlap
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV_FULL)
    mask = cv2.bitwise_or(
        cv2.inRange(hsv, np.array([0,            sat_min, val_min]), np.array([red_hue_max, 255, 255])),
        cv2.inRange(hsv, np.array([red_hue_wrap, sat_min, val_min]), np.array([255,         255, 255])),
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)                 # remove specks
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)  # smooth the outline
    # The mask is the single-channel (gray) image Hough runs on
    mask_blur = cv2.GaussianBlur(mask, (9, 9), 2)
    circles = cv2.HoughCircles(mask_blur, cv2.HOUGH_GRADIENT, dp=1, minDist=min_dist,
                               param1=hough_p1, param2=hough_p2,
                               minRadius=min_radius, maxRadius=max_radius)
    detections = (circles[0] if circles is not None else np.empty((0, 3))).astype(np.float32)

    if refine_centroid and len(detections):
        n, labels, stats, cents = cv2.connectedComponentsWithStats(mask)
        h, w = mask.shape
        uv = np.round(detections[:, :2]).astype(int)
        lbls = labels[np.clip(uv[:, 1], 0, h - 1), np.clip(uv[:, 0], 0, w - 1)]
        counts = np.bincount(lbls, minlength=n)
        for i, lbl in enumerate(lbls):
            # Skip if the centre is outside the mask, or the blob holds several
            # circles (touching M&Ms): keep the Hough result for those
            if lbl == 0 or counts[lbl] > 1:
                continue
            detections[i, :2] = cents[lbl]
            detections[i, 2] = np.sqrt(stats[lbl, cv2.CC_STAT_AREA] / np.pi)

    return detections, mask