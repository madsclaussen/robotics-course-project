import sys
from pathlib import Path
import time

import numpy as np
import matplotlib

SAVE = "--save" in sys.argv
if SAVE:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cv2

import argparse

from robotics import (D_DEFAULT as d, ik_path, T04, T05, inverse_kinematics)
from robotics.hardware import Robot, SimRobot
from robotics.basic_opencv import open_camera, grab
from robotics.coordinate_transformations import img_to_world, camera_pose_for_transform
from robotics.mnms_recognition import detect_red_mnms
from robotics.line_recontion import detect_line
from robotics.trajectory import QuinticTrajectory, bungee_jump, via_velocities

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

        frame = grab(cap)
        cv2.imshow("cam", frame)
        cv2.waitKey(500)

        LOOK_Q = inverse_kinematics(np.array([100.,0.,180.]), -1)
        robot.move_q(LOOK_Q, wait = True)
        print("checkpoint2")


        cv2.waitKey(1000)
        frame = grab(cap, flush=20)
        cv2.imshow("cam", frame)
        cv2.waitKey(1000)

        # ----- Find points of interest in image plane ----

        if args.task == "mnm":
            uv_points, mask = detect_red_mnms(frame)
            while len(uv_points) == 0:
                frame = grab(cap)
                uv_points, mask = detect_red_mnms(frame)
            uv_points = uv_points[:,0:2]
            print("\n\nUv points \n", uv_points)            
            plane_z = TABLE_Z + 10

            for point in uv_points:
                cv2.circle(frame, center=(int(point[0]), int(point[1])), radius=20, color=(255,255,255), thickness= 10)

            cv2.imshow("cam", frame)
            cv2.waitKey(5000)

        else:
            uv_points = detect_line(frame, n_out = 10)
            while uv_points is None:
                frame = grab(cap)
                uv_points = detect_line(frame, n_out = 10)
            plane_z = TABLE_Z


        # ----- Go from image to world points --------
        print(robot.read_q())
        camera_pose = camera_pose_for_transform(robot.read_q())
        print("\n\nCamerapose\n", camera_pose,"\n")

        world_points = img_to_world(uv_points, K = K, dist = dist, T_wc = camera_pose, plane_z = plane_z)
        x4z = -1
        
        print("\n\nWorld points",world_points, "\n")
        if args.task == "mnm":
            world_points = bungee_jump(world_points, 40)

        if np.isnan(world_points).any():
            raise RuntimeError("ray missed the table - check viewing pose")

        print("\n\nWorld points",world_points, "\n")

        # ---- Generate path -------
        world_points[:,2] += 0
        current_point = T04(robot.read_q())[:3, 3]
        world_points = np.vstack([current_point, world_points])

        q_via = ik_path(world_points.T, x4z = x4z)

        time_end = 10.0
        tsim  = np.arange(0., time_end, 0.1) 

        times = np.linspace(0., time_end, len(q_via))

        if args.task != "mnm":
            qd_via = via_velocities(world_points, q_via, times)
        else:
            qd_via = np.zeros_like(q_via)

        trajectory = QuinticTrajectory(
            q_via = q_via,
            qd_via = qd_via,
            times = times
            )
        
        if args.task != "mnm":
            current_q = q_via[0]
            current_q[3] = np.deg2rad(90)
            robot.move_q(current_q, wait=True)
        robot.move_q(q_via[0], wait=True)                        # land exactly on the end point
        
        t0 = time.time()
        while (t := time.time() - t0) <= time_end:
            q, _, _ = trajectory.evaluate(t)
            robot.move_q(q, wait=False)
            
            frame = grab(cap, flush=0)
            cv2.imshow("cam", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        robot.move_q(q_via[-1], wait=True)                        # land exactly on the end point

        cap.release()
        cv2.destroyAllWindows()
    robot.move_q([0,-0.1,0,0])
    robot.close()


""" 
        Q, Qd, Qdd = trajectory.sample(tsim)

        if (Q < CALIB["q_min"][:, None]).any() or (Q > CALIB["q_max"][:, None]).any():
            print(Q)
            raise RuntimeError("trajectory exceeds joint limits")

        print("Starting, Going to first via point")
        # ---- Go through the path

        frame = grab(cap, flush = 0)
        cv2.imshow("cam", frame)
        cv2.waitKey(1000)
        t0 = time.time()

        for t, q in zip(tsim, Q.T):
            time.sleep(max(0.0, t0 + t - time.time()))
            robot.move_q(q, wait= False)

            frame = grab(cap, flush = 0)
            cv2.imshow("cam", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"): 
                break
                
"""


if __name__ == "__main__":
    main()
