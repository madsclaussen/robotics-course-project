"""
Calibrate a camera from checkerboard images using OpenCV's SB corner finder.

Usage:
    python calibrate_camera.py                          # defaults: calib_imgs/, 9x6 inner corners, 15 mm
    python calibrate_camera.py --cols 9 --rows 6 --square 25 --show

--cols / --rows are INNER corners (squares - 1), e.g. a 10x7 board -> 9x6.
Output: camera_calib.npz with K, dist, image_size, rms, square_mm
Load later with:
    d = np.load("camera_calib.npz"); K, dist = d["K"], d["dist"]
"""
import argparse
import glob
import os

import cv2
import numpy as np



# Windows parameters
WINDOW_NAME = "Image ouput"
WINDOW_SIZE = (600, 600)   # (width, height) in pixels



def main():
    p = argparse.ArgumentParser()
    p.add_argument("--folder", default="calib_imgs")
    p.add_argument("--cols", type=int, default=9, help="inner corners horizontally")
    p.add_argument("--rows", type=int, default=6, help="inner corners vertically")
    p.add_argument("--square", type=float, default=15.0, help="measured square size [mm]")
    p.add_argument("--out", default="camera_calib.npz")
    p.add_argument("--show", action="store_true", help="show detected corners per image")
    a = p.parse_args()

    pattern = (a.cols, a.rows)

    # 3D corner coordinates on the board (z = 0), in mm
    objp = np.zeros((a.cols * a.rows, 3), np.float32)
    objp[:, :2] = np.mgrid[0:a.cols, 0:a.rows].T.reshape(-1, 2) * a.square

    files = sorted(
        f for ext in ("*.png", "*.jpg", "*.jpeg", "*.bmp")
        for f in glob.glob(os.path.join(a.folder, ext))
    )
    if not files:
        raise SystemExit(f"No images found in '{a.folder}'")

    obj_points, img_points, used = [], [], []
    image_size = None
    flags = cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY


    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(WINDOW_NAME, *WINDOW_SIZE)


    for f in files:
        img = cv2.imread(f)
        if img is None:
            print(f"  skip (unreadable): {f}")
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        size = gray.shape[::-1]  # (width, height)
        if image_size is None:
            image_size = size
        elif size != image_size:
            print(f"  skip (size {size} != {image_size}): {f}")
            continue

        found, corners = cv2.findChessboardCornersSB(gray, pattern, flags)
        print(f"  {'OK  ' if found else 'FAIL'} {os.path.basename(f)}")
        if not found:
            continue

        obj_points.append(objp)
        img_points.append(corners)
        used.append(f)

        if a.show:
            vis = img.copy()
            cv2.drawChessboardCorners(vis, pattern, corners, found)
            cv2.imshow(WINDOW_NAME, vis)
            cv2.waitKey(300)

    if a.show:
        cv2.destroyAllWindows()

    if len(used) < 3:
        raise SystemExit(f"Only {len(used)} usable images - need at least 3 (10-20 recommended)")

    # CALIB_FIX_K3: keep k3 = 0 (avoids overfitting the 6th-order radial term)
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        obj_points, img_points, image_size, None, None, flags=cv2.CALIB_FIX_K3
    )

    # Per-image reprojection error (helps spotting bad images)
    print("\nPer-image reprojection error [px]:")
    for f, op, ip, rv, tv in zip(used, obj_points, img_points, rvecs, tvecs):
        proj, _ = cv2.projectPoints(op, rv, tv, K, dist)
        err = np.sqrt(np.mean(np.sum((ip.reshape(-1, 2) - proj.reshape(-1, 2)) ** 2, axis=1)))
        print(f"  {err:6.3f}  {os.path.basename(f)}")

    np.set_printoptions(precision=4, suppress=True)
    print(f"\nImages used: {len(used)}/{len(files)}, image size {image_size}")
    print(f"RMS reprojection error: {rms:.3f} px  (good: < 0.5, ok: < 1)")
    print("K =\n", K)
    print("dist (k1 k2 p1 p2 k3) =", dist.ravel())

    np.savez(a.out, K=K, dist=dist, image_size=np.array(image_size),
             rms=rms, square_mm=a.square)
    print(f"\nSaved {a.out}")


if __name__ == "__main__":
    main()