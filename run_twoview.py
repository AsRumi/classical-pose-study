#!/usr/bin/env python3
"""Experiment 1: two-view relative pose for every (scene, detector, estimator) on frame pairs at fixed gaps.

For each scene, pairs (i, i+gap) in capture (name) order are sampled evenly along the sequence for each gap.
Each pair: detect -> ratio-test matching -> essential matrix (RANSAC or MAGSAC, 1 px, p=0.999) -> recoverPose.
Errors vs. the COLMAP reference pose: rotation angle, translation-direction angle (sign-free), max of the two.
One CSV per (scene, detector) in results/raw/ (resumable: existing files are skipped), merged into
results/twoview_pairs.csv.

python run_twoview.py --data downloads [--pairs-per-gap 60] [--gaps 1 2 4 8 16 32] [--workers 2]
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cpose import features as F  # noqa: E402
from cpose import geometry as G  # noqa: E402
from cpose.scene import SCENES, load_scene  # noqa: E402

FIELDS = ["scene", "detector", "estimator", "i", "j", "gap", "name1", "name2", "gt_rot_deg", "gt_baseline", "gt_baseline_rel",
          "kp1", "kp2", "matches", "inliers", "inlier_ratio", "success", "err_R", "err_t", "err_max",
          "t_detect_s", "t_match_s", "t_estimate_s"]


def sample_pairs(n: int, gaps, per_gap: int):
    pairs = []
    for g in gaps:
        if g >= n:
            continue
        starts = np.unique(np.round(np.linspace(0, n - 1 - g, per_gap)).astype(int))
        pairs += [(int(i), int(i + g), g) for i in starts]
    return pairs


def run_job(data, scene_name, detector, gaps, per_gap, out_csv):
    cv2.setNumThreads(1)
    scene = load_scene(data, scene_name)
    pairs = sample_pairs(len(scene.views), gaps, per_gap)
    needed = sorted({i for i, _, _ in pairs} | {j for _, j, _ in pairs})
    feats = {}
    for k in needed:
        gray = cv2.imread(str(scene.views[k].path), cv2.IMREAD_GRAYSCALE)
        feats[k] = F.detect(gray, detector)
    rows = []
    for i, j, g in pairs:
        a, b = scene.views[i], scene.views[j]
        (p1, d1, td1), (p2, d2, td2) = feats[i], feats[j]
        i1, i2, tm = F.match(d1, d2, detector)
        R_gt, t_gt = G.relative_pose(a.R, a.t, b.R, b.t)
        gt_rot = G.rotation_error_deg(R_gt, np.eye(3))
        base = float(np.linalg.norm(a.center - b.center))
        for est in G.ESTIMATORS:
            t0 = time.perf_counter()
            r = G.estimate_pose(p1[i1], p2[i2], a.K, b.K, est)
            te = time.perf_counter() - t0
            if r is None:
                eR = et = em = float("inf")
                n_in, ok = 0, 0
            else:
                R, t, inl = r
                eR, et = G.rotation_error_deg(R, R_gt), G.translation_error_deg(t, t_gt)
                em, n_in, ok = max(eR, et), int(inl.sum()), 1
            rows.append([scene_name, detector, est, i, j, g, a.name, b.name, round(gt_rot, 4),
                         round(base, 6), round(base / scene.extent, 6),
                         len(p1), len(p2), len(i1), n_in, round(n_in / max(len(i1), 1), 4), ok,
                         eR, et, em, round((td1 + td2) / 2, 5), round(tm, 5), round(te, 5)])
    tmp = out_csv.with_suffix(".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(FIELDS)
        w.writerows(rows)
    tmp.replace(out_csv)
    return scene_name, detector, len(pairs), len(needed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default=str(HERE / "results"))
    ap.add_argument("--scenes", nargs="+", default=list(SCENES))
    ap.add_argument("--detectors", nargs="+", default=list(F.DETECTORS))
    ap.add_argument("--gaps", nargs="+", type=int, default=[1, 2, 4, 8, 16, 32])
    ap.add_argument("--pairs-per-gap", type=int, default=60)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    out = Path(a.out)
    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    config = {"scenes": a.scenes, "detectors": a.detectors, "estimators": list(G.ESTIMATORS), "gaps": a.gaps,
              "pairs_per_gap": a.pairs_per_gap, "max_keypoints": F.MAX_KEYPOINTS, "ratio": F.RATIO,
              "ransac_thresh_px": 1.0, "ransac_prob": 0.999, "ransac_max_iters": 10000,
              "opencv": cv2.__version__, "numpy": np.__version__, "python": platform.python_version(),
              "cpu": platform.processor(), "workers": a.workers}
    (out / "config_twoview.json").write_text(json.dumps(config, indent=1))

    jobs = [(s, d) for s in a.scenes for d in a.detectors if not (raw / f"{s}_{d}.csv").exists()]
    print(f"{len(jobs)} jobs to run ({len(a.scenes) * len(a.detectors) - len(jobs)} already done)", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(run_job, a.data, s, d, a.gaps, a.pairs_per_gap, raw / f"{s}_{d}.csv") for s, d in jobs]
        for fu in as_completed(futs):
            s, d, n_pairs, n_img = fu.result()
            print(f"  done {s:8s} {d:6s}: {n_pairs} pairs, {n_img} images  [{time.time() - t0:.0f}s]", flush=True)

    merged = out / "twoview_pairs.csv"
    with open(merged, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(FIELDS)
        n = 0
        for s in a.scenes:
            for d in a.detectors:
                with open(raw / f"{s}_{d}.csv") as g:
                    r = csv.reader(g)
                    next(r)
                    for row in r:
                        w.writerow(row)
                        n += 1
    print(f"merged {n} rows -> {merged}  (total {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
