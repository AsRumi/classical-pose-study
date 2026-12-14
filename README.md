# When Do Classical Features Recover Camera Geometry?

**A reference-based study of two-view pose for Gaussian-Splatting pipelines**
Mohammed Mutahar · Daoud Sherkawi — CS5330 Pattern Recognition and Computer Vision, Northeastern University

## What this project is

Our proposal, *Ask Your Room*, set out to answer spatially grounded language queries ("which mug is next to the laptop?") inside 3D Gaussian Splatting (3DGS) reconstructions of indoor scenes. We built and verified the full 3DGS environment on a free Colab T4 GPU (see [`original_3dgs_attempt/`](original_3dgs_attempt/)), but training was killed twice by the out-of-memory killer while loading the training images, before the first iteration.

Every stage of that pipeline depends on camera poses, so we studied that stage instead. This repository benchmarks the **classical two-view pipeline** (feature detection → ratio-test matching → essential matrix with a robust estimator → pose recovery) against COLMAP reference reconstructions:

- **4 detectors** (SIFT, ORB, AKAZE, BRISK) × **2 robust estimators** (RANSAC, MAGSAC++)
- **1,080 image pairs** from three indoor scenes (Mip-NeRF 360 *room*, *counter*; LERF *teatime*) at six controlled view separations → **8,640 pose estimates**
- **Three experiments:** two-view pose accuracy (pose AUC), triangulation against the reference point cloud, and rotation drift when chaining estimates
- **Baseline vs. protocol:** we test whether the statistics a pipeline computes about itself (inlier count, reprojection error) predict its true accuracy

The full write-up is in [`report/`](report/) (NeurIPS 2020 format).

![Method overview](figures/method_overview.png)

## Key results

Excerpt of [`results/tables/overall_by_detector_estimator.md`](results/tables/overall_by_detector_estimator.md) (all 1,079 valid pairs):

| Detector | Estimator | AUC@5° | AUC@10° | AUC@20° | median rot. err (°) | median trans. err (°) |
|---|---|---:|---:|---:|---:|---:|
| SIFT | MAGSAC++ | 37.92 | 47.62 | 54.65 | 1.08 | 3.66 |
| SIFT | RANSAC | 38.73 | 48.28 | 55.07 | 1.01 | 3.24 |
| ORB | MAGSAC++ | 29.08 | 40.22 | 49.10 | 2.30 | 6.14 |
| ORB | RANSAC | 24.08 | 35.89 | 45.32 | 2.81 | 7.91 |
| AKAZE | MAGSAC++ | 30.71 | 41.43 | 49.67 | 1.84 | 5.46 |
| AKAZE | RANSAC | 28.97 | 39.28 | 47.60 | 2.29 | 6.72 |
| BRISK | MAGSAC++ | 31.51 | 41.93 | 50.08 | 1.73 | 5.65 |
| BRISK | RANSAC | 28.47 | 38.76 | 46.79 | 2.29 | 7.37 |

- **SIFT is the most accurate detector** on every scene.
- **MAGSAC++ helps the binary detectors** (ORB, AKAZE, BRISK) and is several times faster than RANSAC at estimation; it does not help SIFT.
- **Accuracy collapses as views separate** ([`figures/auc10_vs_gap.png`](figures/auc10_vs_gap.png)).
- **Internal statistics mislead:** inlier counts track error *within* a detector but rank detectors wrongly (ORB has the most inliers on *room* and the lowest accuracy), and points with sub-pixel reprojection error are still several percent of the scene away from the reference ([`results/tables/internal_stats_vs_error.md`](results/tables/internal_stats_vs_error.md), [`results/tables/pointcloud.md`](results/tables/pointcloud.md)).
- **One sequence discontinuity ruins a chained trajectory** ([`figures/rotation_drift.png`](figures/rotation_drift.png)), which is why global bundle adjustment matters.

| Matches (SIFT vs. ORB) | Accuracy vs. view separation |
|---|---|
| ![Example matches](figures/example_matches.png) | ![AUC vs gap](figures/auc10_vs_gap.png) |

## Repository layout

```
cpose/                   library: COLMAP reader, scene loading, features + matching, two-view geometry
run_twoview.py           Experiment 1: two-view pose on all (scene, detector, estimator, gap) pairs
run_pointcloud.py        Experiment 2: triangulation vs. the COLMAP point cloud
run_drift.py             Experiment 3: chained rotation drift
make_assets.py           tables (results/tables), figures (figures/), results/numbers.json
make_diagram.py          method overview figure
make_tex.py              LaTeX number macros + tables for the report (report/generated/)
results/                 experiment outputs (CSV), summary tables, numbers.json, original_attempt.json
figures/                 all figures
report/                  report.tex (NeurIPS 2020 style), generated inputs, figures
tests/                   unit tests for the geometry (synthetic two-view scenes)
original_3dgs_attempt/   the original 3D Gaussian Splatting pipeline (Colab), see its README
```

## Reproducing the results

Everything runs on a CPU. Tested with Python 3.13 on Windows.

```bash
python -m venv .venv
.venv/Scripts/activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pytest -q tests                   # geometry unit tests
```

**Data.** Place the three scenes under `downloads/` (git-ignored), each with its image folder and COLMAP model:

```
downloads/room/{images_2/, sparse/0/}      # Mip-NeRF 360: http://storage.googleapis.com/gresearch/refraw360/360_v2.zip
downloads/counter/{images_2/, sparse/0/}   # same archive
downloads/teatime/{images/, sparse/0/}     # LERF scenes with COLMAP poses, as released by LangSplat (see its README)
```

`original_3dgs_attempt/scripts/data/download_benchmarks.sh` automates the download on Colab.

**Run** (about 25 minutes for Experiment 1 with 2 worker processes; the others take a few minutes each):

```bash
python run_twoview.py   --data downloads --workers 2
python run_pointcloud.py --data downloads
python run_drift.py     --data downloads
python make_diagram.py
python make_assets.py   --data downloads
python make_tex.py
```

Every number in the tables, figures and report is produced by these scripts; `results/numbers.json` collects the values the report cites.

**Report.** Upload `report/` (`report.tex`, `neurips_2020.sty`, `generated/`, `figures/`) to Overleaf, or compile locally with `pdflatex report.tex` (twice).
