"""Smooth fly-through path through training cameras (numpy/scipy only).

Keyframes = every k-th camera-to-world pose in capture (name) order. Positions follow a centripetal
Catmull-Rom spline through the keyframe centers; rotations are SLERPed between keyframes. Frames are
spaced by chord length, so the virtual camera moves at a near-constant speed.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def choose_k(n_cams: int, target_keyframes: int = 25) -> int:
    return max(1, round(n_cams / target_keyframes))


def _catmull_rom(p0, p1, p2, p3, u, alpha=0.5):
    """Centripetal Catmull-Rom between p1 and p2 at u in [0, 1] (Barry-Goldman pyramid)."""
    def tj(ti, a, b):
        return ti + max(np.linalg.norm(b - a), 1e-9) ** alpha
    t0 = 0.0
    t1 = tj(t0, p0, p1)
    t2 = tj(t1, p1, p2)
    t3 = tj(t2, p2, p3)
    t = t1 + u * (t2 - t1)
    a1 = (t1 - t) / (t1 - t0) * p0 + (t - t0) / (t1 - t0) * p1
    a2 = (t2 - t) / (t2 - t1) * p1 + (t - t1) / (t2 - t1) * p2
    a3 = (t3 - t) / (t3 - t2) * p2 + (t - t2) / (t3 - t2) * p3
    b1 = (t2 - t) / (t2 - t0) * a1 + (t - t0) / (t2 - t0) * a2
    b2 = (t3 - t) / (t3 - t1) * a2 + (t - t1) / (t3 - t1) * a3
    return (t2 - t) / (t2 - t1) * b1 + (t - t1) / (t2 - t1) * b2


def make_path(c2ws: np.ndarray, n_frames: int, k: int, clamp: bool = False) -> np.ndarray:
    """c2ws: (N, 4, 4) camera-to-world poses in capture order. Returns (n_frames, 4, 4)."""
    keys = c2ws[::k]
    if len(keys) < 2:
        keys = c2ws[[0, -1]]
    P = keys[:, :3, 3]
    ext =np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    seg_len = np.linalg.norm(np.diff(P, axis=0), axis=1)
    seg_len = np.where(seg_len < 1e-9, 1e-9, seg_len)
    cum = np.concatenate([[0.0], np.cumsum(seg_len)])
    s = np.linspace(0.0, cum[-1], n_frames)
    seg = np.clip(np.searchsorted(cum, s, side="right") - 1, 0, len(P) - 2)
    u = (s - cum[seg]) / seg_len[seg]
    pos = np.array([_catmull_rom(ext[i], ext[i + 1], ext[i + 2], ext[i + 3], ui) for i, ui in zip(seg, u)])
    if clamp:
        lo, hi = c2ws[:, :3, 3].min(0), c2ws[:, :3, 3].max(0)
        pos = np.clip(pos, lo, hi)
    rots = Rotation.from_matrix(keys[:, :3, :3])
    rot = Slerp(cum, rots)(np.clip(s, 0, cum[-1])).as_matrix()
    out = np.tile(np.eye(4), (n_frames, 1, 1))
    out[:, :3, :3] = rot
    out[:, :3, 3] = pos
    return out
