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
                      jacobian_stylus, jacobian_camera, reduced_jacobian, ik_path, is_reachable, T04, T05)
from robotics.hardware import Robot, SimRobot
import cv2
from robotics.basic_opencv import open_camera, grab
from robotics.coordinate_transformations import img_to_world, camera_pose_for_transform
from robotics.mnms_recognition import detect_red_mnms
from robotics.line_recontion import detect_line
from robotics.trajectory import QuinticTrajectory

# ---- Robot and camera calibrations ---------------------------------------
CALIB = dict(
    signs=(1, 1, 1, 1),          # flip a sign if the joint moves the wrong way
    offsets=(0, 0, 0, 0),        # [rad] so that commanded q=0 is the Figure-1 pose
    q_min=np.deg2rad([-150, -100, -150, -150]),
    q_max=np.deg2rad([150, 100, 150, 150]),
    speed=80,
)
TABLE_Z = 0.0                    # [mm] height of the table surface in frame 0
cam_calib = np.load("calibration/camera_calib.npz")
K, dist = cam_calib["K"], cam_calib["dist"]
WIDTH, HEIGHT = cam_calib["image_size"]
# ---------------------------------------------------------------------------

def main():
    print("main")

    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--port", default="/dev/ttyACM0")
    ap.add_argument("--task", default="mnm")
    ap.add_argument("--cam", type=int, default=1, help="camera index (omit to skip)")
    args = ap.parse_args()

    robot = SimRobot() if args.sim else Robot(args.port, **CALIB)
    with robot:
        cap = open_camera(args.cam, width=WIDTH, height=HEIGHT)
        cv2.namedWindow("cam")


        # ----- Home the robot ----

        LOOK_Q = np.deg2rad([0, -45, 0, -135])
        robot.move_q(LOOK_Q, wait = True) #home
        frame = grab(cap)

        # ----- Find points of interest in image plane ----

        if args.task == "mnm":
            uv_points, _ = detect_red_mnms(frame)
            while len(uv_points) == 0:
                frame = grab(cap)
                uv_points, _ = detect_red_mnms(frame)
            uv_points = uv_points[:,0:2]
            plane_z = TABLE_Z + 5.0

        else:
            uv_points = detect_line(frame, n_out = 10)
            while uv_points is None:
                frame = grab(cap)
                uv_points = detect_line(frame, n_out = 10)
            plane_z = TABLE_Z 


        # ----- Go from image to world points --------

        camera_pose = camera_pose_for_transform(robot.read_q())
        world_points = img_to_world(uv_points, K = K, dist = dist, T_wc = camera_pose, plane_z = plane_z)
        x4z = -1

        if np.isnan(world_points).any():
            raise RuntimeError("ray missed the table - check viewing pose")
        
        # ---- Generate path -------

        q_via = ik_path(world_points.T, x4z = x4z)

        tsim  = np.arange(0., 10., 1/30) 
        n_segments = 5

        trajectory = QuinticTrajectory(
            q_via = q_via, 
            qd_via = np.zeros_like(q_via),
            times = np.linspace(0., 10., len(q_via))
            )

        Q, Qd, Qdd = trajectory.sample(tsim)

        if (Q < CALIB["q_min"][:, None]).any() or (Q > CALIB["q_max"][:, None]).any():
            raise RuntimeError("trajectory exceeds joint limits")

        # ---- Go through the path
        robot.move_q(q_via[0], wait=True)
        t0 = time.time()
        for t, q in zip(tsim, Q.T):
            time.sleep(max(0.0, t0 + t - time.time()))
            robot.move_q(q, wait= False)

            frame = grab(cap, flush = 0)
            cv2.imshow("cam", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
