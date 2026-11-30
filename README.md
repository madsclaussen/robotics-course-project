# Robotics project (python)

The formulas from the MATLAB part implemented in Python.
This repo is mainly the vision part of the report: finding the M&Ms with the camera and moving the robot to them. It also includes a line following part when you use: `python start.py --task line` 

    pip install -r requirements.txt
    python start.py --sim          # no robot attached
    python start.py --port /dev/ttyACM0 --cam 1

`robotics/` has the kinematics, trajectories, Dynamixel driver and the camera/M&M stuff.
`calibration/` is for the camera calibration (checkerboard pdf is in there).
`test_on_pc_camera.py` tests the detection on a laptop webcam or an image (`--image`).s
