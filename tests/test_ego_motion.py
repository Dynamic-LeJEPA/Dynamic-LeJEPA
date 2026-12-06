import numpy as np
from scipy.spatial.transform import Rotation as Rot
from dlejepa.data_nuscenes import ego_motion_from_metadata


def _pose(yaw, t):
    q = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]          # (w, x, y, z) as in nuScenes
    return (Rot.from_quat([q[1], q[2], q[3], q[0]]).as_matrix(), np.asarray(t, float))


def test_forward_step_in_ego_frame():
    yaw = 1.3
    p1 = _pose(yaw, [600.0, 1600.0, 0.0])
    p2 = _pose(yaw + 0.02, [600.0 + 0.5 * np.cos(yaw), 1600.0 + 0.5 * np.sin(yaw), 0.0])
    e = ego_motion_from_metadata({1: p1, 2: p2}, 1, 2)
    assert np.allclose(e, [0, 0, 0.02, 0.5, 0, 0], atol=1e-5)
