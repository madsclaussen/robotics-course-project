"""Path and trajectory planning (Problems 3, 6, 7)."""
import numpy as np

from .kinematics import D_DEFAULT, inverse_kinematics, joint_velocities

def bungee_jump(world_points, height=30):
    """World points (N, 3) -> world points (2N-1, 3) with a "jump" point between each pair.

    Between each pair of consecutive points an extra point is inserted:
        - X and Y: the midpoint of the two points
        - Z: the mean of the two heights plus `height`

    height : extra lift at the midpoint, in the same units as world_points (mm)

    Returns new_world_points (2N-1, 3). N < 2 returns the input unchanged (as a copy).
    """
    P = np.asarray(world_points, dtype=float).reshape(-1, 3)
    if len(P) < 2:
        return P.copy()

    mid = (P[:-1] + P[1:]) / 2.0          # (N-1, 3) midpoints
    mid[:, 2] += height                   # lift the midpoints

    out = np.empty((2 * len(P) - 1, 3))
    out[0::2] = P                         # originals at even indices
    out[1::2] = mid                       # jump points at odd indices
    return out

def via_velocities(P, q_via, times, x4z_dot=0.0, d=D_DEFAULT):
    """Joint velocities at the via points that make the tip move along the path.

    P      : (N, 3) Cartesian via points of the tip [mm]
    q_via  : (N, 4) joint configurations at those points (from ik_path)
    times  : (N,) times of the via points

    The tip velocity at each interior via point is the central difference
    (P[i+1] - P[i-1]) / (t[i+1] - t[i-1]), i.e. tangent to the path, and it is
    mapped to joint space with the reduced Jacobian. Start and end are at rest.
    """
    P, q_via, times = np.asarray(P, float), np.asarray(q_via, float), np.asarray(times, float)
    qd_via = np.zeros_like(q_via)
    for i in range(1, len(P) - 1):
        v = (P[i + 1] - P[i - 1]) / (times[i + 1] - times[i - 1])
        qd_via[i] = joint_velocities(q_via[i], v, x4z_dot, d)
    return qd_via


def quintic_coeffs(t0, tf, q0, v0, a0, qf, vf, af):
    """Coefficients a0..a5 of a quintic polynomial meeting the boundary conditions."""
    M = np.array([
        [1, t0, t0**2, t0**3,    t0**4,     t0**5],
        [0, 1,  2*t0,  3*t0**2,  4*t0**3,   5*t0**4],
        [0, 0,  2,     6*t0,     12*t0**2,  20*t0**3],
        [1, tf, tf**2, tf**3,    tf**4,     tf**5],
        [0, 1,  2*tf,  3*tf**2,  4*tf**3,   5*tf**4],
        [0, 0,  2,     6*tf,     12*tf**2,  20*tf**3],
    ], dtype=float)
    return np.linalg.solve(M, [q0, v0, a0, qf, vf, af])


class QuinticTrajectory:
    """Piecewise quintic joint trajectory through via points.

    q_via  : (m x 4) joint positions at the via points
    qd_via : (m x 4) joint velocities at the via points
    times  : (m,) times of the via points
    Accelerations at via points are set to zero.
    """

    def __init__(self, q_via, qd_via, times):
        self.times = np.asarray(times, dtype=float)
        q_via, qd_via = np.asarray(q_via), np.asarray(qd_via)
        nseg, nj = len(times) - 1, q_via.shape[1]

        # The matrix A holds the quintic equation coefficient.
        self.A = np.zeros((nseg, 6, nj))
        for s in range(nseg):
            for k in range(nj):
                self.A[s, :, k] = quintic_coeffs(
                    self.times[s], self.times[s + 1],
                    q_via[s, k], qd_via[s, k], 0.0,
                    q_via[s + 1, k], qd_via[s + 1, k], 0.0)

    def segment(self, t):
        """ This finds the corresponding segment index, for the time t """
        s = int(np.searchsorted(self.times, t, side="right")) - 1
        return min(max(s, 0), len(self.A) - 1)

    def evaluate(self, t):
        """Return (q, qd, qdd) at time t."""
        A = self.A[self.segment(t)] # Extract the correct quintic equation segment
        tv = np.array([1, t, t**2, t**3, t**4, t**5])
        tvd = np.array([0, 1, 2*t, 3*t**2, 4*t**3, 5*t**4])
        tvdd = np.array([0, 0, 2, 6*t, 12*t**2, 20*t**3])
        return tv @ A, tvd @ A, tvdd @ A

    def sample(self, tsim):
        """Evaluate on an array of times -> q, qd, qdd each (4 x len(tsim))."""
        out = np.array([np.column_stack(self.evaluate(t)) for t in tsim])  # N x 4 x 3
        return out[:, :, 0].T, out[:, :, 1].T, out[:, :, 2].T
