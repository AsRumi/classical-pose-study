#!/usr/bin/env python3
"""Experiment 3: rotation drift when chaining consecutive two-view estimates (visual odometry without BA).

For each scene, the first N+1 frames in capture order; for each detector (MAGSAC) the relative rotations of
consecutive pairs are composed: R_0k_est = R_(k-1,k) ... R_(0,1). Drift at frame k = angle between R_0k_est
and the reference R_k R_0^T. A failed pair contributes the identity (counted in `failures`).
Output: results/drift.csv.

python run_drift.py --data downloads [--frames 60]
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cpose import features as F  # noqa: E402
from cpose import geometry as G  # noqa: E402
from cpose.scene import SCENES, load_scene  # noqa: E402

FIELDS = ["scene", "detector", "k", "drift_deg", "gt_cum_rot_deg", "step_err_R", "failures"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default=str(HERE / "results"))
    ap.add_argument("--frames", type=int, default=60)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for sname in SCENES:
        scene = load_scene(a.data, sname)
        views = scene.views[: a.frames + 1]
        for det in F.DETECTORS:
            feats = [F.detect(cv2.imread(str(v.path), cv2.IMREAD_GRAYSCALE), det)[:2] for v in views]
            R_acc, fails = np.eye(3), 0
            for k in range(1, len(views)):
                va, vb = views[k - 1], views[k]
                (p1, d1), (p2, d2) = feats[k - 1], feats[k]
                i1, i2, _ = F.match(d1, d2, det)
                R_gt_step, _ = G.relative_pose(va.R, va.t, vb.R, vb.t)
                r = G.estimate_pose(p1[i1], p2[i2], va.K, vb.K, "MAGSAC")
                if r is None:
                    R_step, fails = np.eye(3), fails + 1
                else:
                    R_step = r[0]
                R_acc = R_step @ R_acc
                R_gt_cum = views[k].R @ views[0].R.T
                rows.append([sname, det, k, G.rotation_error_deg(R_acc, R_gt_cum),
                             G.rotation_error_deg(R_gt_cum, np.eye(3)), G.rotation_error_deg(R_step, R_gt_step), fails])
            print(f"  {sname:8s} {det:6s}: drift after {len(views) - 1} steps = {rows[-1][3]:.2f} deg, failures {fails}", flush=True)
    with open(out / "drift.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(FIELDS)
        w.writerows(rows)
    print(f"{len(rows)} rows -> {out / 'drift.csv'}")


if __name__ == "__main__":
    main()
