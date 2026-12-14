import numpy as np
from scipy.spatial.transform import Rotation

from cpose import geometry as G


def synthetic_pair(n=400, noise=0.3, outliers=0.3, seed=0):
    rng = np.random.default_rng(seed)
    K = np.array([[800.0, 0, 640], [0, 800.0, 360], [0, 0, 1]])
    X = np.c_[rng.uniform(-2, 2, n), rng.uniform(-1.5, 1.5, n), rng.uniform(4, 8, n)]
    R = Rotation.from_euler("xyz", [3, -12, 2], degrees=True).as_matrix()
    t = np.array([0.8, 0.05, 0.1])
    x1 = (K @ X.T).T
    x1 = x1[:, :2] / x1[:, 2:]
    Xc2 = (R @ X.T).T + t
    x2 = (K @ Xc2.T).T
    x2 = x2[:, :2] / x2[:, 2:]
    x1 += rng.normal(0, noise, x1.shape)
    x2 += rng.normal(0, noise, x2.shape)
    m = int(outliers * n)
    x2[:m] = rng.uniform([0, 0], [1280, 720], (m, 2))
    return x1, x2, K, R, t, X


def test_relative_pose_composition():
    R1 = Rotation.random(random_state=1).as_matrix()
    R2 = Rotation.random(random_state=2).as_matrix()
    t1, t2 = np.array([0.1, 2, -1.0]), np.array([1.0, 0.5, 0.3])
    R, t = G.relative_pose(R1, t1, R2, t2)
    Xw = np.array([0.3, -0.2, 5.0])
    np.testing.assert_allclose(R @ (R1 @ Xw + t1) + t, R2 @ Xw + t2, atol=1e-12)


def test_estimate_exact_without_noise():
    x1, x2, K, R, t, _ = synthetic_pair(noise=0.0)
    R_est, t_est, inl = G.estimate_pose(x1, x2, K, K, "MAGSAC")
    assert G.rotation_error_deg(R_est, R) < 1e-3 and G.translation_error_deg(t_est, t) < 1e-3
    assert inl[:120].mean() < 0.05 and inl[120:].mean() > 0.95


def test_estimate_recovers_pose_with_noise_and_outliers():
    x1, x2, K, R, t, _ = synthetic_pair(noise=0.3)
    for est in ("RANSAC", "MAGSAC"):
        R_est, t_est, inl = G.estimate_pose(x1, x2, K, K, est)
        assert G.rotation_error_deg(R_est, R) < 2.0
        assert G.translation_error_deg(t_est, t) < 3.0
        assert inl[:120].mean() < 0.05 and inl[120:].mean() > 0.85   # outliers rejected


def test_error_metrics():
    R = Rotation.from_euler("z", 10, degrees=True).as_matrix()
    assert abs(G.rotation_error_deg(R, np.eye(3)) - 10) < 1e-9
    assert abs(G.translation_error_deg(np.array([1, 0, 0.0]), np.array([-1, 0, 0.0]))) < 1e-9  # sign-free
    assert abs(G.translation_error_deg(np.array([1, 0, 0.0]), np.array([1, 1, 0.0])) - 45) < 1e-9


def test_pose_auc():
    assert G.pose_auc([0, 0, 0, 0]) == [1.0, 1.0, 1.0]
    assert G.pose_auc([np.inf] * 3) == [0.0, 0.0, 0.0]
    # half the pairs at 5 deg, half failed: recall rises linearly 0 -> 0.5 over [0, 5], then stays 0.5
    a5, a10, a20 = G.pose_auc([5.0, np.inf])
    assert abs(a5 - 0.0) < 1e-9                    # an error exactly at the threshold is not counted
    assert abs(a10 - (0.5 * 5 * 0.5 + 5 * 0.5) / 10) < 1e-9
    assert abs(a20 - (0.5 * 5 * 0.5 + 15 * 0.5) / 20) < 1e-9


def test_triangulation_and_reprojection():
    x1, x2, K, R, t, X = synthetic_pair(noise=0.0, outliers=0.0)
    Xe = G.triangulate(x1, x2, K, K, R, t)
    np.testing.assert_allclose(Xe, X, atol=1e-6)
    assert G.reprojection_error(Xe, x2, K, R, t).max() < 1e-6
