"""Local features (SIFT, ORB, AKAZE, BRISK) and descriptor matching with Lowe's ratio test."""
from __future__ import annotations

import time

import cv2
import numpy as np

DETECTORS = ("SIFT", "ORB", "AKAZE", "BRISK")
MAX_KEYPOINTS = 8000
RATIO = 0.8


def make_detector(name: str):
    if name == "SIFT":
        return cv2.SIFT_create(nfeatures=MAX_KEYPOINTS)
    if name == "ORB":
        return cv2.ORB_create(nfeatures=MAX_KEYPOINTS)
    if name == "AKAZE":
        return cv2.AKAZE_create()
    if name == "BRISK":
        return cv2.BRISK_create()
    raise ValueError(name)


def norm_type(name: str) -> int:
    return cv2.NORM_L2 if name == "SIFT" else cv2.NORM_HAMMING


def detect(gray: np.ndarray, name: str):
    """Returns (pts (N,2) float32, descriptors, seconds). All detectors capped at MAX_KEYPOINTS by response."""
    det = make_detector(name)
    t0 = time.perf_counter()
    kps = det.detect(gray, None)
    if len(kps) > MAX_KEYPOINTS:
        kps = sorted(kps, key=lambda k: -k.response)[:MAX_KEYPOINTS]
    kps, desc = det.compute(gray, kps)
    dt = time.perf_counter() - t0
    if desc is None or len(kps) == 0:
        return np.zeros((0, 2), np.float32), None, dt
    return np.array([k.pt for k in kps], dtype=np.float32), desc, dt


def match(desc1, desc2, name: str, ratio: float = RATIO):
    """kNN (k=2) brute-force matching + ratio test. Returns (idx1, idx2, seconds)."""
    t0 = time.perf_counter()
    if desc1 is None or desc2 is None or len(desc1) < 2 or len(desc2) < 2:
        return np.zeros(0, int), np.zeros(0, int), time.perf_counter() - t0
    bf = cv2.BFMatcher(norm_type(name), crossCheck=False)
    knn = bf.knnMatch(desc1, desc2, k=2)
    i1, i2 = [], []
    for m in knn:
        if len(m) == 2 and m[0].distance < ratio * m[1].distance:
            i1.append(m[0].queryIdx)
            i2.append(m[0].trainIdx)
    return np.array(i1, int), np.array(i2, int), time.perf_counter() - t0
