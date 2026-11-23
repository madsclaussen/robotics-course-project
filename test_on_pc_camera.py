import sys
from pathlib import Path
import time

import numpy as np
import matplotlib
import cv2

SAVE = "--save" in sys.argv
if SAVE:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

import argparse

from robotics import (D_DEFAULT as d, forward_kinematics, origins, inverse_kinematics,
                      jacobian_stylus, jacobian_camera, reduced_jacobian,
                      circle_points, ik_path, circle_trajectory, is_reachable, T04)
from robotics.dynamics import build_model
from robotics.hardware import Robot, SimRobot
import cv2
from robotics.basic_opencv import open_camera, grab
from robotics.line_recontion import detect_line, draw_line

# ---- calibrate these on your robot ---------------------------------------
CALIB = dict(
    signs=(1, 1, 1, 1),          # flip a sign if the joint moves the wrong way
    offsets=(0, 0, 0, 0),        # [rad] so that commanded q=0 is the Figure-1 pose
    q_min=np.deg2rad([-150, -100, -150, -150]),
    q_max=np.deg2rad([150, 100, 150, 150]),
    speed=80,
)
TABLE_Z = 0.0                    # [mm] height of the table surface in frame 0
# Camera intrinsics (placeholder -- get real values with cv2.calibrateCamera)
K = np.array([[600.0, 0, 320], [0, 600.0, 240], [0, 0, 1]])
# ---------------------------------------------------------------------------
q = (0.1, 0.1, 0.1, -0.1);

def move_to_point(robot, p, x4z=0.0):
    if not is_reachable(p, x4z):
        raise ValueError(f"point {p} not reachable")
    q = inverse_kinematics(p, x4z)
    robot.move_q(q)
    return q


def plot_result(frame, curve, dbg):
    """Matplotlib view of every step of the line-detection pipeline."""
    from matplotlib.colors import ListedColormap

    fig, axs = plt.subplots(3, 4, figsize=(20, 12))
    ax = axs.ravel()
    H, W = dbg["gray"].shape

    # row used for the 1-D profile: through the middle of the detected line
    row = int(round(curve[len(curve) // 2, 1])) if curve is not None else H // 2
    row = min(max(row, 0), H - 1)

    def show(i, img, title, cmap="gray", **kw):
        ax[i].imshow(img, cmap=cmap, **kw)
        ax[i].set_title(title, fontsize=10)
        ax[i].set_axis_off()

    # --- 1. illumination-independent contrast -------------------------------
    show(0, frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
         "1. input frame", vmin=0, vmax=255)
    show(1, dbg["background"], "2. background = closing(blurred gray)\n"
         "(thin dark line erased, lighting kept)", vmin=0, vmax=255)
    show(2, dbg["contrast"], "3. contrast = background - gray\n(black-hat)",
         cmap="magma")
    for i in (0, 1, 2):
        ax[i].axhline(row, color="c", ls="--", lw=1)

    a = ax[3]
    u = np.arange(W)
    a.plot(u, dbg["gray"][row], color="0.4", label="blurred gray")
    a.plot(u, dbg["background"][row], color="tab:orange", label="background")
    a.plot(u, dbg["contrast"][row], color="tab:purple", label="contrast")
    a.axhline(dbg["thresh"], color="tab:red", ls=":", label=f"threshold = {dbg['thresh']:.0f}")
    a.set_xlim(0, W - 1); a.set_ylim(0, 255)
    a.set_xlabel("u [px]"); a.set_ylabel("grey level")
    a.set_title(f"4. profile along row v = {row} (dashed cyan line)", fontsize=10)
    a.legend(fontsize=8, loc="center right")

    # --- 2. threshold + cleanup ---------------------------------------------
    a = ax[4]
    c = dbg["contrast"].ravel()
    a.hist(c, bins=np.arange(257), color="tab:purple", log=True)
    if dbg["otsu"] is not None:
        a.axvline(dbg["otsu"], color="tab:blue", ls="--", label=f"Otsu = {dbg['otsu']:.0f}")
    a.axvline(dbg["min_thresh"], color="0.5", ls="--", label=f"min_thresh = {dbg['min_thresh']}")
    a.axvline(dbg["thresh"], color="tab:red", lw=2, label=f"used = {dbg['thresh']:.0f}")
    a.set_xlim(0, max(int(c.max()) + 5, dbg["thresh"] + 10))
    a.set_xlabel("contrast"); a.set_ylabel("pixel count (log)")
    a.set_title("5. contrast histogram & threshold\nthresh = max(Otsu, min_thresh)", fontsize=10)
    a.legend(fontsize=8)

    show(5, dbg["thresholded"], f"6. contrast > {dbg['thresh']:.0f}")
    show(6, dbg["opened"], "7. opening (remove specks)")
    show(7, dbg["closed"], "8. closing (fill gaps / holes)")

    # --- 3. blob selection, skeleton, fit -----------------------------------
    labels, best = dbg["labels"], dbg["best_label"]
    n = labels.max()
    rng = np.random.default_rng(1)
    colors = np.vstack([[0, 0, 0], 0.3 + 0.7 * rng.random((max(n, 1), 3))])
    show(8, labels, f"9. connected components: {n} blob(s)",
         cmap=ListedColormap(colors), vmin=0, vmax=max(n, 1), interpolation="nearest")
    if best is not None:
        ys, xs = np.nonzero(labels == best)
        ax[8].plot([xs.min(), xs.max(), xs.max(), xs.min(), xs.min()],
                   [ys.min(), ys.min(), ys.max(), ys.max(), ys.min()], "w--", lw=1)
    areas = np.sort(dbg["areas"])[::-1][:3]
    show(9, dbg["mask"], "10. largest blob kept\n"
         f"areas (top 3): {', '.join(map(str, areas))} px, min_area = {dbg['min_area']}")

    show(10, dbg["skeleton"], "11. skeleton + ordering\n(colour = position along the path)")
    o = dbg["ordered"]
    if len(o):
        sc = ax[10].scatter(o[:, 0], o[:, 1], c=np.arange(len(o)), cmap="viridis", s=2)
        ax[10].plot(*o[0], "go", ms=6); ax[10].plot(*o[-1], "bo", ms=6)

    show(11, frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
         "12. spline fit on the frame", vmin=0, vmax=255)
    if curve is not None:
        ax[11].plot(curve[:, 0], curve[:, 1], "r-", lw=2, label="fitted line")
        ax[11].plot(curve[:, 0], curve[:, 1], "r.", ms=4)
        ax[11].plot(*curve[0], "go", label="start")
        ax[11].plot(*curve[-1], "bo", label="end")
        ax[11].legend(loc="upper right", fontsize=8)
    else:
        ax[11].text(W / 2, H / 2, "no line found", color="r", ha="center")

    fig.tight_layout()
    if SAVE:
        fig.savefig("figures/line_detection.png", dpi=110)
        print("saved figures/line_detection.png")
    else:
        plt.show()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cam", type=int, default=None, help="camera index")
    ap.add_argument("--image", type=str, default=None, help="test on an image file instead")
    ap.add_argument("--save", action="store_true", help="save the matplotlib figure instead of showing it")
    args = ap.parse_args()

    if args.image is not None:
        frame = cv2.imread(args.image, cv2.IMREAD_GRAYSCALE)
        if frame is None:
            raise IOError(f"could not read {args.image}")
        curve, dbg = detect_line(frame, n_out = 10, return_debug=True)
        print("curve", curve)
        plot_result(frame, curve, dbg)
        return

    if args.cam is None:
        raise SystemExit("Specify --cam <index> or --image <file>")
    cap = open_camera(args.cam)
    cv2.namedWindow("cam")
    print("keys:  p = plot current frame with matplotlib,  q = quit")

    while True:
        frame = grab(cap)
        curve, dbg = detect_line(frame, n_out=10,return_debug=True)


        view = np.hstack([draw_line(frame, curve),
                          cv2.cvtColor(dbg["mask"], cv2.COLOR_GRAY2BGR)])
        cv2.imshow("cam", view)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("p"):
            plot_result(frame, curve, dbg)
        elif key == ord("q"):
            break
    print("curve:", curve)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
