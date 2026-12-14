#!/usr/bin/env python3
"""Experiment 2: two-view triangulation vs. the COLMAP sparse point cloud.

For each scene, pairs at one gap (default 4) sampled evenly along the sequence; pairs whose reference baseline
is below 1% of the scene extent are skipped (translation is undefined there; rule fixed before any results).
For each detector (MAGSAC): triangulate the inlier matches twice,
  (a) with the estimated pose, translation scaled to the reference baseline length;
  (b) with the reference pose (same matches: isolates match noise from pose error).
Points kept if in front of both cameras with reprojection error < 4 px in both views (for (a): w.r.t. its own pose).
Accuracy = distance from each point (world frame) to its nearest COLMAP 3D point, divided by the scene extent.
Outputs results/pointcloud_pairs.csv and figures/pointcloud_example_<scene>.png.

python run_pointcloud.py --data downloads [--gap 4] [--pairs 10]
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np
from scipy.spatial import cKDTree

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cpose import features as F  # noqa: E402
from cpose import geometry as G  # noqa: E402
from cpose.scene import SCENES, load_scene  # noqa: E402
from run_twoview import sample_pairs  # noqa: E402

MIN_BASELINE_REL = 0.01
MAX_REPROJ_PX = 4.0
FIELDS = ["scene", "detector", "i", "j", "gap", "gt_baseline_rel", "inliers", "n_points_est", "n_points_ref",
          "median_dist_est", "median_dist_ref", "frac_within_1pct_est", "frac_within_1pct_ref",
          "median_reproj_px_est", "err_R", "err_t"]


def keep_mask(X_c1, R, t, p1, p2, K1, K2):
    z1 = X_c1[:, 2]
    z2 = (R @ X_c1.T + t.reshape(3, 1)).T[:, 2]
    e1 = G.reprojection_error(X_c1, p1, K1)
    e2 = G.reprojection_error(X_c1, p2, K2, R, t)
    return (z1 > 0) & (z2 > 0) & (e1 < MAX_REPROJ_PX) & (e2 < MAX_REPROJ_PX), np.maximum(e1, e2)


def to_world(X_c1, view):
    return (view.R.T @ (X_c1 - view.t).T).T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default=str(HERE / "results"))
    ap.add_argument("--fig", default=str(HERE / "figures"))
    ap.add_argument("--gap", type=int, default=4)
    ap.add_argument("--pairs", type=int, default=10)
    a = ap.parse_args()
    out, figdir = Path(a.out), Path(a.fig)
    out.mkdir(parents=True, exist_ok=True)
    figdir.mkdir(parents=True, exist_ok=True)
    rows = []
    for sname in SCENES:
        scene = load_scene(a.data, sname)
        ext = scene.extent
        tree = cKDTree(scene.points_xyz)
        cand = sample_pairs(len(scene.views), [a.gap], 4 * a.pairs)
        pairs = [(i, j, g) for i, j, g in cand
                 if np.linalg.norm(scene.views[i].center - scene.views[j].center) / ext >= MIN_BASELINE_REL]
        pairs = [pairs[k] for k in np.unique(np.round(np.linspace(0, len(pairs) - 1, a.pairs)).astype(int))]
        example = None
        for det in F.DETECTORS:
            for pi, (i, j, g) in enumerate(pairs):
                va, vb = scene.views[i], scene.views[j]
                g1 = cv2.imread(str(va.path), cv2.IMREAD_GRAYSCALE)
                g2 = cv2.imread(str(vb.path), cv2.IMREAD_GRAYSCALE)
                p1, d1, _ = F.detect(g1, det)
                p2, d2, _ = F.detect(g2, det)
                i1, i2, _ = F.match(d1, d2, det)
                R_gt, t_gt = G.relative_pose(va.R, va.t, vb.R, vb.t)
                base_rel = float(np.linalg.norm(va.center - vb.center) / ext)
                r = G.estimate_pose(p1[i1], p2[i2], va.K, vb.K, "MAGSAC")
                if r is None:
                    rows.append([sname, det, i, j, g, round(base_rel, 6), 0, 0, 0, "", "", "", "", "", "inf", "inf"])
                    continue
                R, t_unit, inl = r
                q1, q2 = p1[i1][inl], p2[i2][inl]
                t = t_unit * np.linalg.norm(t_gt)
                Xe = G.triangulate(q1, q2, va.K, vb.K, R, t)
                me, rep = keep_mask(Xe, R, t, q1, q2, va.K, vb.K)
                Xr = G.triangulate(q1, q2, va.K, vb.K, R_gt, t_gt)
                mr, _ = keep_mask(Xr, R_gt, t_gt, q1, q2, va.K, vb.K)
                We, Wr = to_world(Xe[me], va), to_world(Xr[mr], va)
                de = tree.query(We)[0] / ext if len(We) else np.array([])
                dr = tree.query(Wr)[0] / ext if len(Wr) else np.array([])
                rows.append([sname, det, i, j, g, round(base_rel, 6), int(inl.sum()), len(We), len(Wr),
                             float(np.median(de)) if len(de) else "", float(np.median(dr)) if len(dr) else "",
                             float(np.mean(de < 0.01)) if len(de) else "", float(np.mean(dr < 0.01)) if len(dr) else "",
                             float(np.median(rep[me])) if me.any() else "",
                             G.rotation_error_deg(R, R_gt), G.translation_error_deg(t_unit, t_gt)])
                if det == "SIFT" and pi == len(pairs) // 2:
                    example = (We, Wr, (i, j), va, vb)
            print(f"  {sname:8s} {det:6s}: {len(pairs)} pairs", flush=True)
        if example is not None:
            We, Wr, (i, j), va, vb = example
            c = np.median(We, 0)
            near = np.linalg.norm(scene.points_xyz - c, axis=1) < 1.5 * ext
            fig, ax = plt.subplots(1, 2, figsize=(11, 5))
            for k, (u, v, lab) in enumerate([(0, 2, "x-z (top-down)"), (0, 1, "x-y (front)")]):
                ax[k].scatter(scene.points_xyz[near, u], scene.points_xyz[near, v], s=0.3, c="0.75", label="COLMAP sparse points")
                ax[k].scatter(We[:, u], We[:, v], s=1.5, c="tab:red", label="SIFT + MAGSAC two-view (est. pose)")
                for vv, col in [(va, "tab:blue"), (vb, "tab:green")]:
                    ax[k].scatter([vv.center[u]], [vv.center[v]], marker="^", s=60, c=col)
                ax[k].set_title(f"{sname}: frames {i}-{j}, {lab}")
                ax[k].set_aspect("equal", adjustable="datalim")
            ax[0].legend(loc="upper right", fontsize=8, markerscale=6)
            fig.tight_layout()
            fig.savefig(figdir / f"pointcloud_example_{sname}.png", dpi=150)
            plt.close(fig)
    with open(out / "pointcloud_pairs.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(FIELDS)
        w.writerows(rows)
    print(f"{len(rows)} rows -> {out / 'pointcloud_pairs.csv'}")


if __name__ == "__main__":
    main()
