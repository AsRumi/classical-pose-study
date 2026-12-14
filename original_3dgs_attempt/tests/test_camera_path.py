import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "train"))
import camera_path as cp  # noqa: E402


def circle_poses(n=200, r=2.0):
    out = np.tile(np.eye(4), (n, 1, 1))
    for i, a in enumerate(np.linspace(0, 2 * np.pi, n, endpoint=False)):
        out[i, :3, 3] = [r * np.cos(a), 0.3 * np.sin(3 * a), r * np.sin(a)]
        out[i, :3, :3] = Rotation.from_euler("y", -a).as_matrix()
    return out


def test_choose_k():
    assert cp.choose_k(200) == 8 and cp.choose_k(10) == 1 and cp.choose_k(311) == 12


def test_path_passes_keyframes_and_is_smooth():
    poses = circle_poses()
    k = cp.choose_k(len(poses))
    path = cp.make_path(poses, 300, k)
    assert path.shape == (300, 4, 4) and np.isfinite(path).all()
    np.testing.assert_allclose(path[0, :3, 3], poses[0, :3, 3], atol=1e-6)
    np.testing.assert_allclose(path[-1, :3, 3], poses[::k][-1, :3, 3], atol=1e-6)
    R = path[:, :3, :3]
    np.testing.assert_allclose(np.einsum("nij,nkj->nik", R, R), np.tile(np.eye(3), (300, 1, 1)), atol=1e-6)
    steps = np.linalg.norm(np.diff(path[:, :3, 3], axis=0), axis=1)
    assert steps.min() > 0 and steps.max() / np.median(steps) < 3      # no jumps, no stalls
    ang = Rotation.from_matrix(R[1:]).inv() * Rotation.from_matrix(R[:-1])
    assert np.degrees(ang.magnitude()).max() < 5                        # smooth rotation


def test_duplicate_keyframes_and_clamp():
    poses = circle_poses(60)
    poses[10:20] = poses[10]                                            # camera stood still
    path = cp.make_path(poses, 120, 3, clamp=True)
    assert np.isfinite(path).all()
    lo, hi = poses[:, :3, 3].min(0), poses[:, :3, 3].max(0)
    assert (path[:, :3, 3] >= lo - 1e-9).all() and (path[:, :3, 3] <= hi + 1e-9).all()
