"""Two-view geometry: reference relative pose, essential-matrix estimation, error metrics, pose AUC."""
from __future__ import annotations

import cv2
import numpy as np

ESTIMATORS = {"RANSAC": cv2.RANSAC, "MAGSAC": cv2.USAC_MAGSAC}


def relative_pose(R1, t1, R2, t2):
    """World-to-camera poses of views 1 and 2 -> (R, t) with x_cam2 = R x_cam1 + t."""
    R = R2 @ R1.T
    return R, t2 - R @ t1


def normalize(pts: np.ndarray, K: np.ndarray) -> np.ndarray:
    return (pts - K[:2, 2]) / np.array([K[0, 0], K[1, 1]])


def estimate_pose(pts1, pts2, K1, K2, estimator="MAGSAC", thresh_px=1.0, prob=0.999, max_iters=10000):
    """Essential matrix from pixel correspondences + cheirality check.

    Points are normalized with each view's own K; the pixel threshold is converted with the mean focal length.
    Returns (R, t_unit, inlier_mask) or None if no pose could be recovered.
    """
    if len(pts1) < 5:
        return None
    n1, n2 = normalize(pts1, K1), normalize(pts2, K2)
    f = np.mean([K1[0, 0], K1[1, 1], K2[0, 0], K2[1, 1]])
    E, mask = cv2.findEssentialMat(n1, n2, np.eye(3), method=ESTIMATORS[estimator], prob=prob,
                                   threshold=thresh_px / f, maxIters=max_iters)
    if E is None or mask is None:
        return None
    if E.shape != (3, 3):          # several solutions stacked: keep the first
        E = E[:3]
    inl = mask.ravel().astype(bool)
    if inl.sum() < 5:
        return None
    _, R, t, pose_mask = cv2.recoverPose(E, n1, n2, np.eye(3), mask=mask.copy())
    return R, t.ravel() / max(np.linalg.norm(t), 1e-12), inl


def rotation_error_deg(R_est, R_gt) -> float:
    c = (np.trace(R_est.T @ R_gt) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def translation_error_deg(t_est, t_gt) -> float:
    """Angle between translation directions, up to sign (the convention of SuperGlue/LoFTR evaluations)."""
    n = np.linalg.norm(t_est) * np.linalg.norm(t_gt)
    if n < 1e-12:
        return float("nan")
    c = abs(float(np.dot(t_est, t_gt)) / n)
    return float(np.degrees(np.arccos(np.clip(c, 0.0, 1.0))))


def pose_auc(errors, thresholds=(5, 10, 20)) -> list[float]:
    """Area under the recall-vs-error curve up to each threshold (as in SuperGlue). Failures = inf."""
    errors = np.sort(np.asarray(errors, dtype=float))
    errors = np.where(np.isnan(errors), np.inf, errors)
    errors = np.sort(errors)
    recall = (np.arange(len(errors)) + 1) / len(errors)
    errors = np.concatenate([[0.0], errors])
    recall = np.concatenate([[0.0], recall])
    aucs = []
    for t in thresholds:
        last = np.searchsorted(errors, t)
        r = np.concatenate([recall[:last], [recall[last - 1]]])
        e = np.concatenate([errors[:last], [t]])
        aucs.append(float(np.trapezoid(r, x=e) / t))
    return aucs


def triangulate(pts1, pts2, K1, K2, R, t):
    """Points in camera-1 coordinates from pixel correspondences and the relative pose (R, t)."""
    P1 = K1 @ np.hstack([np.eye(3), np.zeros((3, 1))])
    P2 = K2 @ np.hstack([R, t.reshape(3, 1)])
    X = cv2.triangulatePoints(P1, P2, pts1.T.astype(np.float64), pts2.T.astype(np.float64))
    X = (X[:3] / X[3]).T
    return X


def reprojection_error(X, pts, K, R=np.eye(3), t=np.zeros(3)):
    x = (K @ (R @ X.T + t.reshape(3, 1))).T
    return np.linalg.norm(x[:, :2] / x[:, 2:3] - pts, axis=1)
