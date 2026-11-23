import numpy as np
import cv2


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
 
    uv = np.asarray(uv, dtype=np.float64).reshape(-1, 1, 2)
    xy_n = cv2.undistortPoints(uv, K, dist).reshape(-1, 2)      # normalized, z_c = 1
    rays_c = np.column_stack([xy_n, np.ones(len(xy_n))])         # (N,3) image point on normalized place z_c = 1
    rays_w = rays_c @ R_wc.T                                     # (N,3) A direction vector for the world plan
 
    dz = rays_w[:, 2]                                            # world-z change per unit s
    valid = np.abs(dz) > 1e-9                                    # not parallel to the plane
    s = np.full(len(dz), np.nan)
    s[valid] = (plane_z - c_w[2]) / dz[valid]                    # solve c_z + s*dz = plane_z; s = depth along optical axis
    valid &= s > 0                                               # intersection in front of the camera
    s[~valid] = np.nan
 
    return c_w + s[:, None] * rays_w
 