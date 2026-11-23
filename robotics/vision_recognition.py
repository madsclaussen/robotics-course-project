"""Camera helpers for Problem 11 (OpenCV).

Geometry: the camera sits at frame 5. `R_5C` gives the orientation of the
camera's optical frame (OpenCV convention: x right, y down, z forward) in
frame 5. The default assumes the camera looks along x5 (the stylus
direction). Calibrate it (and the intrinsics K) on the real robot.
"""
import numpy as np
import cv2

from .kinematics import CAM_OFFSET_DEFAULT, D_DEFAULT, T05

# Columns = optical axes expressed in frame 5:
#   x_c (image right) = -y5, y_c (image down) = -z5, z_c (forward) = x5.
# This is a guess -- verify on the robot (move an object right in the image
# and check which way the back-projected point moves).
R_5C_DEFAULT = np.column_stack([[0, -1, 0], [0, 0, -1], [1, 0, 0]]).astype(float)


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

# ---------------------------------------------------------------------------
# Line following: dark curve on white paper
#
#   frame -> segment_line -> morph_skeleton -> order_skeleton -> fit_curve
#
# `detect_line(frame)` runs the whole chain and returns an ordered N x 2 array
# of (u, v) pixel coordinates along the line (or None if no line was found).
# ---------------------------------------------------------------------------

def line_contrast(frame, blur=5, bg_ksize=41, steps=None):
    """How much darker each pixel is than its local paper background (uint8).
    The background is estimated with a morphological closing whose kernel is
    wider than the line.
    """
    gray = _to_gray(frame)
    if blur:
        gray = cv2.GaussianBlur(gray, (blur, blur), 0)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (bg_ksize, bg_ksize))
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, k)
    contrast = cv2.subtract(background, gray)
    if steps is not None:
        steps.update(gray=gray, background=background, contrast=contrast)
    return contrast


def segment_line(frame, blur=5, bg_ksize=41, thresh=None, min_contrast=25,
                 open_ksize=3, close_ksize=7, min_area=150, steps=None):
    """Binary mask (uint8, 0/255) of the dark line on the bright paper.

    Thresholds `line_contrast` (illumination-independent). thresh=None uses
    Otsu's method, but never below `min_contrast` grey levels, so an empty
    sheet of paper gives an empty mask instead of amplified noise. Only the
    largest connected blob is kept (removes specks, paper texture, ...).
    """
    if steps is None:
        steps = {}
    contrast = line_contrast(frame, blur, bg_ksize, steps=steps)

    otsu = None
    if thresh is None:
        otsu, _ = cv2.threshold(contrast, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        thresh = max(otsu, min_contrast)
    _, mask = cv2.threshold(contrast, thresh, 255, cv2.THRESH_BINARY)
    steps.update(otsu=otsu, thresh=thresh, min_contrast=min_contrast,
                 thresholded=mask)

    if open_ksize:   # remove small noise
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_ksize, open_ksize))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    steps["opened"] = mask
    if close_ksize:  # fill small holes / gaps in the line
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_ksize, close_ksize))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    steps["closed"] = mask

    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    areas = stats[1:, cv2.CC_STAT_AREA]
    best = 1 + int(np.argmax(areas)) if n > 1 else None
    if best is not None and stats[best, cv2.CC_STAT_AREA] < min_area:
        best = None
    out = (np.zeros_like(mask) if best is None
           else np.where(labels == best, 255, 0).astype(np.uint8))
    steps.update(labels=labels, areas=areas, best_label=best, min_area=min_area,
                 mask=out)
    return out


def _zhang_suen_luts():
    """Lookup tables (one per sub-iteration) over the 8-neighbour code."""
    luts = np.zeros((2, 256), dtype=np.uint8)
    for code in range(256):
        # bit i -> neighbour p(i+2): p2=N, p3=NE, p4=E, p5=SE, p6=S, p7=SW, p8=W, p9=NW
        p = [(code >> i) & 1 for i in range(8)]
        B = sum(p)
        A = sum(p[i] == 0 and p[(i + 1) % 8] == 1 for i in range(8))
        p2, p4, p6, p8 = p[0], p[2], p[4], p[6]
        base = 2 <= B <= 6 and A == 1
        luts[0, code] = base and p2 * p4 * p6 == 0 and p4 * p6 * p8 == 0
        luts[1, code] = base and p2 * p4 * p8 == 0 and p2 * p6 * p8 == 0
    return luts


_ZS_LUTS = _zhang_suen_luts()
# weights so that filter2D gives the neighbour code (bit order as above)
_ZS_KERNEL = np.array([[128, 1, 2],
                       [64, 0, 4],
                       [32, 16, 8]], dtype=np.float32)


def morph_skeleton(mask):
    """Thin a binary mask to a 1-pixel-wide skeleton (Zhang-Suen thinning)."""
    img = (np.asarray(mask) > 0).astype(np.uint8)
    # only work inside the bounding box of the line (plus a 1 px border)
    ys, xs = np.nonzero(img)
    if len(ys) == 0:
        return np.zeros_like(img)
    y0, y1 = max(ys.min() - 1, 0), min(ys.max() + 2, img.shape[0])
    x0, x1 = max(xs.min() - 1, 0), min(xs.max() + 2, img.shape[1])
    roi = img[y0:y1, x0:x1].copy()
    while True:
        changed = False
        for lut in _ZS_LUTS:
            code = cv2.filter2D(roi.astype(np.float32), -1, _ZS_KERNEL,
                                borderType=cv2.BORDER_CONSTANT).astype(np.uint8)
            remove = (roi == 1) & (lut[code] == 1)
            if remove.any():
                roi[remove] = 0
                changed = True
        if not changed:
            break
    out = np.zeros_like(img)
    out[y0:y1, x0:x1] = roi
    return out * 255


def order_skeleton(skel):
    """Order the skeleton pixels along the curve.

    Builds an 8-connected pixel graph and returns its longest shortest path
    (found with two breadth-first sweeps), which drops small side spurs.
    Returns an N x 2 array of (u, v), or an empty array.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import shortest_path

    uv = uv_coordinates(skel)
    n = len(uv)
    if n < 2:
        return uv.astype(float)

    index = -np.ones(skel.shape, dtype=np.int64)
    index[uv[:, 1], uv[:, 0]] = np.arange(n)
    H, W = skel.shape
    rows, cols, w = [], [], []
    for du, dv in ((1, 0), (0, 1), (1, 1), (1, -1)):   # each edge once
        u2, v2 = uv[:, 0] + du, uv[:, 1] + dv
        ok = (u2 >= 0) & (u2 < W) & (v2 >= 0) & (v2 < H)
        j = np.full(n, -1)
        j[ok] = index[v2[ok], u2[ok]]
        ok &= j >= 0
        rows.append(np.nonzero(ok)[0]); cols.append(j[ok])
        w.append(np.full(ok.sum(), np.hypot(du, dv)))
    rows, cols, w = map(np.concatenate, (rows, cols, w))
    G = coo_matrix((w, (rows, cols)), shape=(n, n)).tocsr()

    def farthest(src):
        dist, pred = shortest_path(G, directed=False, indices=src,
                                   return_predecessors=True)
        dist[~np.isfinite(dist)] = -1
        return int(np.argmax(dist)), pred

    a, _ = farthest(0)          # one end of the curve
    b, pred = farthest(a)       # the other end, plus the path back to `a`
    path = [b]
    while path[-1] != a:
        path.append(pred[path[-1]])
    return uv[path[::-1]].astype(float)


def fit_curve(points, n_out=100, smooth=None, step=5):
    """Smoothing-spline fit through ordered (u, v) points.

    points : ordered N x 2 array (e.g. from order_skeleton)
    n_out  : number of evenly spaced samples returned along the curve
    smooth : spline smoothing factor (None -> ~1 px^2 per used point)
    step   : use every `step`-th point (speed + less pixel staircase)
    Returns an n_out x 2 array of (u, v), or None if too few points.
    """
    from scipy.interpolate import splprep, splev

    pts = np.asarray(points, dtype=float)[::step]
    if len(pts) < 4:
        return None
    # drop duplicates (splprep fails on repeated points)
    keep = np.r_[True, np.any(np.diff(pts, axis=0) != 0, axis=1)]
    pts = pts[keep]
    if len(pts) < 4:
        return None
    s = len(pts) if smooth is None else smooth
    tck, _ = splprep(pts.T, s=s, k=3)
    # sample evenly in arc length
    dense = np.array(splev(np.linspace(0, 1, 10 * n_out), tck)).T
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(dense, axis=0), axis=1))]
    t = np.interp(np.linspace(0, arc[-1], n_out), arc, np.linspace(0, 1, len(dense)))
    return np.array(splev(t, tck)).T


def detect_line(frame, n_out=100, return_debug=False, **seg_kw):
    """Full pipeline: frame -> ordered, smoothed line in pixel coordinates.

    Returns curve (n_out x 2 array of (u, v)) or None.
    With return_debug=True returns (curve, steps) where `steps` holds every
    intermediate result of `segment_line` plus skeleton and ordered.
    """
    steps = {}
    mask = segment_line(frame, steps=steps, **seg_kw)
    skel = morph_skeleton(mask)
    ordered = order_skeleton(skel)
    curve = fit_curve(ordered, n_out=n_out) if len(ordered) else None
    if return_debug:
        steps.update(skeleton=skel, ordered=ordered)
        return curve, steps
    return curve


def draw_line(frame, curve, color=(0, 0, 255), thickness=2):
    """Overlay the fitted curve on a copy of the frame (for cv2.imshow)."""
    out = frame.copy()
    if out.ndim == 2:
        out = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
    if curve is not None:
        pts = np.round(curve).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(out, [pts], False, color, thickness)
        cv2.circle(out, tuple(pts[0, 0]), 6, (0, 255, 0), -1)    # start
        cv2.circle(out, tuple(pts[-1, 0]), 6, (255, 0, 0), -1)   # end
    return out


