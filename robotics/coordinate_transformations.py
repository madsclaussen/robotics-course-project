import numpy as np
import cv2
from .kinematics import T05



# ---------------- Projection ----------------
def img_to_world(uv, K, dist, T_wc, plane_z=0.0):
    """Pixels (N,2) -> 3D points (N,3) on the world plane z = plane_z.
 
    K, dist : camera intrinsics and distortion coefficients
    T_wc    : 4x4 pose of the optical camera frame in the world/base frame,
              e.g. camera_pose(q)
    plane_z : height of the plane in the world frame
 
    Output is in the same units as T_wc's translation and plane_z (mm with
    camera_pose). NaN rows where the ray misses the plane (parallel or behind
    the camera).
    """
    # Extract the rotation and center point of the camera
    R_wc, c_w = T_wc[:3, :3], T_wc[:3, 3]

    # Re write to open cv format
    uv = np.asarray(uv, dtype=np.float64).reshape(-1, 1, 2)
    # This functions constructs a list of all the images points in a fictional plane in front of the camera (z_c=1)
    xy_n = cv2.undistortPoints(uv, K, dist).reshape(-1, 2)      # normalized, z_c = 1
    
    # We just add a z coordinate of z=1, so we get 3D points
    rays_c = np.column_stack([xy_n, np.ones(len(xy_n))])         # (N,3) image point on normalized place z_c = 1
    
    #Rotate the rays from camera frame to world frame
    rays_w = rays_c @ R_wc.T                                     # (N,3) A direction vector for the world plan

    
    dz = rays_w[:, 2]                                            # world-z change per unit s
    valid = np.abs(dz) > 1e-9                                    # not parallel to the plane

    # s is a placeholder for all the different lengths of the ray from the camera to plane
    s = np.full(len(dz), np.nan)

    # Only for the valid s's, we find out how much along the ray we have to move, to get to the top of the e.g. m&m
    s[valid] = (plane_z - c_w[2]) / dz[valid]                    # solve c_z + s*dz = plane_z; s = depth along optical axis
    valid &= s > 0                                               # intersection in front of the camera
    # Set all the none valid to nan
    s[~valid] = np.nan

    # return a list of 3D points, that correspond to the "end points" of walking along the rays to z0
    return c_w + s[:, None] * rays_w


# Optical camera axes expressed in frame 5 (columns): x_c = image right,
# y_c = image down, z_c = optical axis = x5 (along the stylus).
# Verify the first two columns on the robot.
R_5C = np.column_stack([[0, 0, -1], [0, -1, 0], [1, 0, 0]]).astype(float)

def camera_pose_for_transform(q):
    """4x4 pose of the OpenCV camera frame in the world frame, for joint angles q."""
    T = T05(q).copy()
    T[:3, :3] = T[:3, :3] @ R_5C
    return T
 