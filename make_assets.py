#!/usr/bin/env python3
"""Tables, figures and results/numbers.json from the experiment CSVs (no number is typed by hand).

Main accuracy metric: pose AUC at 5/10/20 deg on max(rotation error, translation-direction error), over pairs
whose reference baseline is >= 1% of the scene extent ("valid pairs"; the rule was fixed before results).
Rotation-only AUC is also reported over all pairs. Failed estimates count as infinite error.

python make_assets.py [--data downloads]   (--data only for the example-match figure)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cpose.geometry import pose_auc  # noqa: E402

RES, FIG, TAB = HERE / "results", HERE / "figures", HERE / "results" / "tables"
MIN_BASELINE_REL = 0.01
DET_ORDER = ["SIFT", "ORB", "AKAZE", "BRISK"]
COLORS = {"SIFT": "#1f77b4", "ORB": "#d62728", "AKAZE": "#2ca02c", "BRISK": "#9467bd"}


def auc3(x):
    return pose_auc(x.to_numpy())


def write_table(df: pd.DataFrame, name: str, floatfmt=".3f"):
    df.to_csv(TAB / f"{name}.csv", index=False)
    (TAB / f"{name}.md").write_text(df.to_markdown(index=False, floatfmt=floatfmt) + "\n", encoding="utf-8")


def summarize(g: pd.DataFrame) -> pd.Series:
    v = g[g.valid]
    a5, a10, a20 = auc3(v.err_max)
    r5, r10, r20 = auc3(g.err_R)
    return pd.Series({
        "pairs_valid": len(v), "success_%": 100 * v.success.mean(),
        "AUC@5": 100 * a5, "AUC@10": 100 * a10, "AUC@20": 100 * a20,
        "rotAUC@5_all": 100 * r5, "rotAUC@10_all": 100 * r10,
        "med_err_R": v.err_R.median(), "med_err_t": v.err_t.median(),
        "med_matches": v.matches.median(), "med_inliers": v.inliers.median(),
        "med_inlier_ratio": v.inlier_ratio.median(),
        "detect_ms/img": 1000 * g.t_detect_s.mean(), "match_ms": 1000 * g.t_match_s.mean(),
        "estimate_ms": 1000 * g.t_estimate_s.mean(),
    })


def main():
    global RES, FIG, TAB
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(HERE / "downloads"))
    ap.add_argument("--results", default=str(RES))
    ap.add_argument("--figures", default=str(FIG))
    a = ap.parse_args()
    RES, FIG = Path(a.results), Path(a.figures)
    TAB = RES / "tables"
    TAB.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    nums = {}

    # ---------------- Experiment 1: two-view pose ----------------
    df = pd.read_csv(RES / "twoview_pairs.csv")
    for c in ("err_R", "err_t", "err_max"):
        df[c] = df[c].astype(float).fillna(np.inf)
    df["valid"] = df.gt_baseline_rel >= MIN_BASELINE_REL
    df["detector"] = pd.Categorical(df.detector, DET_ORDER, ordered=True)
    one = df[df.estimator == "MAGSAC"]  # one row per pair for pair statistics
    nums["n_pairs_total"] = int(len(one) / len(DET_ORDER))
    nums["n_pair_estimates"] = int(len(df))
    deg = one[one.detector == "SIFT"].groupby("scene").apply(lambda g: pd.Series(
        {"pairs": len(g), "degenerate_pairs": int((~g.valid).sum()), "valid_pairs": int(g.valid.sum())}),
        include_groups=False).reset_index()
    write_table(deg, "pairs_per_scene", ".0f")
    nums["pairs_per_scene"] = deg.set_index("scene").to_dict(orient="index")
    by_gap = one[one.detector == "SIFT"].groupby(["scene", "gap"]).agg(
        pairs=("valid", "size"), degenerate=("valid", lambda v: int((~v).sum())),
        median_gt_rot_deg=("gt_rot_deg", "median"), median_baseline_rel=("gt_baseline_rel", "median")).reset_index()
    write_table(by_gap, "pairs_by_gap", ".3f")

    overall = df.groupby(["detector", "estimator"], observed=True).apply(summarize, include_groups=False).reset_index()
    write_table(overall, "overall_by_detector_estimator", ".2f")
    nums["overall"] = {f"{r['detector']}/{r['estimator']}": {k: float(v) for k, v in r.items()
                                                             if k not in ("detector", "estimator")}
                       for r in overall.to_dict(orient="records")}

    per_scene = df[df.estimator == "MAGSAC"].groupby(["scene", "detector"], observed=True).apply(
        summarize, include_groups=False).reset_index()[["scene", "detector", "pairs_valid", "success_%", "AUC@5", "AUC@10",
                                                        "AUC@20", "med_err_R", "med_err_t", "med_inliers"]]
    write_table(per_scene, "per_scene_magsac", ".2f")
    nums["per_scene_magsac"] = {f"{r['scene']}/{r['detector']}": {k: float(v) for k, v in r.items() if k not in ("scene", "detector")}
                                for r in per_scene.to_dict(orient="records")}

    est = overall.pivot(index="detector", columns="estimator", values="AUC@10").reset_index()
    est["MAGSAC-RANSAC"] = est["MAGSAC"] - est["RANSAC"]
    write_table(est, "ransac_vs_magsac_auc10", ".2f")
    nums["ransac_vs_magsac_auc10"] = {r["detector"]: {k: float(v) for k, v in r.items() if k != "detector"}
                                      for r in est.to_dict(orient="records")}

    gapt = df[(df.estimator == "MAGSAC") & df.valid].groupby(["scene", "detector", "gap"], observed=True).err_max.apply(
        lambda x: 100 * pose_auc(x.to_numpy())[1]).reset_index(name="AUC@10")
    write_table(gapt.pivot_table(index=["scene", "gap"], columns="detector", values="AUC@10", observed=True).reset_index(),
                "auc10_by_gap_magsac", ".1f")

    # Fig: AUC@10 vs gap
    scenes = list(dict.fromkeys(df.scene))
    fig, ax = plt.subplots(1, len(scenes), figsize=(4.2 * len(scenes), 3.6), sharey=True)
    for k, s in enumerate(scenes):
        for d in DET_ORDER:
            g = gapt[(gapt.scene == s) & (gapt.detector == d)]
            ax[k].plot(g.gap, g["AUC@10"], "o-", c=COLORS[d], label=d)
        ax[k].set_xscale("log", base=2)
        ax[k].set_xticks(sorted(df.gap.unique()))
        ax[k].set_xticklabels(sorted(df.gap.unique()))
        ax[k].set_title(s)
        ax[k].set_xlabel("frame gap between the two views")
        ax[k].grid(alpha=0.3)
    ax[0].set_ylabel("pose AUC@10° (%)")
    ax[0].legend()
    fig.tight_layout()
    fig.savefig(FIG / "auc10_vs_gap.png", dpi=150)
    plt.close(fig)

    # Fig: error CDF
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for d in DET_ORDER:
        for e, ls in (("MAGSAC", "-"), ("RANSAC", "--")):
            v = df[(df.detector == d) & (df.estimator == e) & df.valid].err_max.to_numpy()
            xs = np.sort(v)
            ys = np.arange(1, len(xs) + 1) / len(xs)
            ax[0].plot(xs, ys, ls, c=COLORS[d], label=f"{d} {e}")
        vr = df[(df.detector == d) & (df.estimator == "MAGSAC")].err_R.to_numpy()
        xs = np.sort(vr)
        ax[1].plot(xs, np.arange(1, len(xs) + 1) / len(xs), c=COLORS[d], label=d)
    ax[0].set_xlim(0, 30)
    ax[0].set_xlabel("max(rotation, translation) error (deg), valid pairs")
    ax[0].set_ylabel("fraction of pairs")
    ax[0].legend(fontsize=7, ncol=2)
    ax[1].set_xlim(0, 10)
    ax[1].set_xlabel("rotation error (deg), all pairs, MAGSAC")
    ax[1].legend(fontsize=8)
    for x in ax:
        x.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "error_cdf.png", dpi=150)
    plt.close(fig)

    # Fig: translation error vs baseline (degeneracy)
    m = df[(df.estimator == "MAGSAC") & (df.detector == "SIFT")]
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    for s, mk in zip(scenes, "o^s"):
        g = m[m.scene == s]
        ax.scatter(g.gt_baseline_rel, np.minimum(g.err_t, 90), s=8, marker=mk, alpha=0.6, label=s)
    ax.axvline(MIN_BASELINE_REL, c="k", ls=":", lw=1)
    ax.set_xscale("log")
    ax.set_xlabel("reference baseline / scene extent")
    ax.set_ylabel("translation-direction error (deg)")
    ax.set_title("SIFT + MAGSAC")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "terr_vs_baseline.png", dpi=150)
    plt.close(fig)

    # Fig: runtime vs accuracy
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    overall["pipeline_ms"] = 2 * overall["detect_ms/img"] + overall["match_ms"] + overall["estimate_ms"]
    for r in overall.to_dict(orient="records"):
        ax.scatter(r["pipeline_ms"], r["AUC@10"], c=COLORS[r["detector"]], marker="o" if r["estimator"] == "MAGSAC" else "x", s=50)
        ax.annotate(f'{r["detector"]}/{r["estimator"][0]}', (r["pipeline_ms"], r["AUC@10"]), fontsize=7,
                    xytext=(4, 2), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_xlabel("mean time per pair (ms, 2 detections + matching + estimation, 1 CPU thread)")
    ax.set_ylabel("pose AUC@10° (%)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "time_vs_accuracy.png", dpi=150)
    plt.close(fig)
    write_table(overall[["detector", "estimator", "pipeline_ms", "detect_ms/img", "match_ms", "estimate_ms", "AUC@10"]],
                "runtime", ".1f")
    nums["runtime"] = {f"{r['detector']}/{r['estimator']}": {"pipeline_ms": float(r["pipeline_ms"]), "estimate_ms": float(r["estimate_ms"]),
                                                             "detect_ms": float(r["detect_ms/img"]), "match_ms": float(r["match_ms"])}
                       for r in overall.to_dict(orient="records")}
    nums["auc10_by_gap"] = {f"{r["scene"]}/{r["detector"]}/g{int(r["gap"])}": float(r["AUC@10"]) for r in gapt.to_dict(orient="records")}
    nums["pairs_by_gap"] = {f"{r.scene}/g{int(r.gap)}": {"median_gt_rot_deg": float(r.median_gt_rot_deg),
                                                        "median_baseline_rel": float(r.median_baseline_rel)} for r in by_gap.itertuples()}

    # ---------------- Experiment 2: point cloud ----------------
    if (RES / "pointcloud_pairs.csv").exists():
        pc = pd.read_csv(RES / "pointcloud_pairs.csv")
        pc["detector"] = pd.Categorical(pc.detector, DET_ORDER, ordered=True)
        t = pc.groupby(["scene", "detector"], observed=True).agg(
            pairs=("i", "size"), med_points=("n_points_est", "median"),
            median_dist_est=("median_dist_est", "median"), median_dist_ref=("median_dist_ref", "median"),
            within_1pct_est=("frac_within_1pct_est", "median"), within_1pct_ref=("frac_within_1pct_ref", "median"),
            reproj_px=("median_reproj_px_est", "median")).reset_index()
        for c in ("median_dist_est", "median_dist_ref"):
            t[c] = 100 * t[c]
        for c in ("within_1pct_est", "within_1pct_ref"):
            t[c] = 100 * t[c]
        t = t.rename(columns={"median_dist_est": "med_dist_%ext_est", "median_dist_ref": "med_dist_%ext_ref",
                              "within_1pct_est": "%pts_within_1%ext_est", "within_1pct_ref": "%pts_within_1%ext_ref"})
        write_table(t, "pointcloud", ".2f")
        nums["pointcloud"] = {f"{r['scene']}/{r['detector']}": {k: float(v) for k, v in r.items() if k not in ("scene", "detector")}
                              for r in t.to_dict(orient="records")}

    # ---------------- Experiment 3: drift ----------------
    if (RES / "drift.csv").exists():
        dr = pd.read_csv(RES / "drift.csv")
        fig, ax = plt.subplots(1, len(scenes), figsize=(4.2 * len(scenes), 3.4), sharey=False)
        for k, s in enumerate(scenes):
            for d in DET_ORDER:
                g = dr[(dr.scene == s) & (dr.detector == d)]
                ax[k].plot(g.k, g.drift_deg, c=COLORS[d], label=d)
            ax[k].set_title(s)
            ax[k].set_xlabel("frames chained")
            ax[k].grid(alpha=0.3)
        ax[0].set_ylabel("accumulated rotation drift (deg)")
        ax[0].legend()
        fig.tight_layout()
        fig.savefig(FIG / "rotation_drift.png", dpi=150)
        plt.close(fig)
        # reference rotation of every consecutive step (to identify sequence discontinuities)
        gt_step = {}
        try:
            from cpose import geometry as G
            from cpose.scene import load_scene
            for s in scenes:
                v = load_scene(a.data, s).views
                for k in range(1, int(dr[dr.scene == s].k.max()) + 1):
                    gt_step[(s, k)] = G.rotation_error_deg(*[G.relative_pose(v[k - 1].R, v[k - 1].t, v[k].R, v[k].t)[0]], np.eye(3))
        except Exception as e:
            print("reference step rotations unavailable:", e)
        recs = []
        for (s, d), g in dr.sort_values("k").groupby(["scene", "detector"]):
            bad = g[g.step_err_R > 5.0]
            first = int(bad.k.iloc[0]) if len(bad) else None
            before = g[g.k < first].drift_deg.iloc[-1] if first and first > 1 else (g.drift_deg.iloc[-1] if first is None else 0.0)
            recs.append({"scene": s, "detector": d, "k": int(g.k.iloc[-1]), "drift_deg": g.drift_deg.iloc[-1],
                         "gt_cum_rot_deg": g.gt_cum_rot_deg.iloc[-1], "median_step_err": g.step_err_R.median(),
                         "steps_err>5deg": len(bad), "first_bad_step": first if first else "none",
                         "gt_rot_of_first_bad_step": gt_step.get((s, first), float("nan")) if first else float("nan"),
                         "drift_before_first_bad": before})
        last = pd.DataFrame(recs)
        last["detector"] = pd.Categorical(last.detector, DET_ORDER, ordered=True)
        last = last.sort_values(["scene", "detector"])
        if gt_step:
            nums["drift_gt_step_rot_max"] = {s: float(max(v for (ss, _), v in gt_step.items() if ss == s)) for s in scenes}
        write_table(last, "drift_final", ".2f")
        nums["drift_final"] = {f"{r['scene']}/{r['detector']}": {k: (float(v) if isinstance(v, (int, float, np.number)) else str(v))
                                                                  for k, v in r.items() if k not in ("scene", "detector")}
                               for r in last.to_dict(orient="records")}

    # ---------------- Internal statistics vs. reference accuracy (baseline vs. protocol) ----------------
    from scipy.stats import spearmanr
    v = df[(df.estimator == "MAGSAC") & df.valid & df.success.astype(bool)].copy()
    v["err_cap"] = np.minimum(v.err_max, 180.0)
    recs = []
    for d in DET_ORDER:
        g = v[v.detector == d]
        rho_n, p_n = spearmanr(g.inliers, g.err_cap)
        rho_r, p_r = spearmanr(g.inlier_ratio, g.err_cap)
        hi = g[g.inliers >= g.inliers.quantile(0.75)]
        recs.append({"detector": d, "pairs": len(g), "rho_inliers_vs_err": rho_n, "p_inliers": p_n,
                     "rho_inlier_ratio_vs_err": rho_r, "p_ratio": p_r,
                     "top25%_inliers_med_err": hi.err_max.median(),
                     "top25%_inliers_err>10deg_%": 100 * (hi.err_max > 10).mean(),
                     "pairs_err_R>90deg": int((df[(df.detector == d) & (df.estimator == "MAGSAC")].err_R > 90).sum())})
    corr = pd.DataFrame(recs)
    write_table(corr, "internal_stats_vs_error", ".3f")
    nums["internal_stats_vs_error"] = {r["detector"]: {k: float(x) for k, x in r.items() if k != "detector"} for r in recs}
    rk = []
    for s_ in scenes:
        g = v[v.scene == s_]
        med_in = g.groupby("detector", observed=True).inliers.median()
        auc = g.groupby("detector", observed=True).err_max.apply(lambda x: 100 * pose_auc(x.to_numpy())[1])
        for d in DET_ORDER:
            rk.append({"scene": s_, "detector": d, "median_inliers": med_in[d], "rank_by_inliers": int(med_in.rank(ascending=False)[d]),
                       "AUC@10": auc[d], "rank_by_AUC@10": int(auc.rank(ascending=False)[d])})
    ranks = pd.DataFrame(rk)
    write_table(ranks, "rank_inliers_vs_accuracy", ".1f")
    nums["rank_inliers_vs_accuracy"] = {f"{r['scene']}/{r['detector']}": {k: float(x) for k, x in r.items() if k not in ("scene", "detector")} for r in rk}
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    for d in DET_ORDER:
        g = v[v.detector == d]
        ax.scatter(g.inliers, np.maximum(g.err_cap, 1e-2), s=5, alpha=0.4, c=COLORS[d], label=d)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.axhline(10, c="k", ls=":", lw=1)
    ax.set_xlabel("RANSAC inliers (internal statistic)")
    ax.set_ylabel("max(rot, trans) error vs. reference (deg)")
    ax.legend(markerscale=3, fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "inliers_vs_error.png", dpi=150)
    plt.close(fig)

    # ---------------- Example matches ----------------
    try:
        import cv2
        from cpose import features as F
        from cpose import geometry as G
        from cpose.scene import load_scene
        sc = load_scene(a.data, "room")
        i, j = 100, 108
        va, vb = sc.views[i], sc.views[j]
        im1, im2 = cv2.imread(str(va.path)), cv2.imread(str(vb.path))
        fig, ax = plt.subplots(2, 1, figsize=(10, 7))
        for k, d in enumerate(("SIFT", "ORB")):
            p1, d1, _ = F.detect(cv2.cvtColor(im1, cv2.COLOR_BGR2GRAY), d)
            p2, d2, _ = F.detect(cv2.cvtColor(im2, cv2.COLOR_BGR2GRAY), d)
            i1, i2, _ = F.match(d1, d2, d)
            r = G.estimate_pose(p1[i1], p2[i2], va.K, vb.K, "MAGSAC")
            inl = r[2] if r else np.zeros(len(i1), bool)
            canvas = np.concatenate([im1, im2], axis=1)[:, :, ::-1]
            ax[k].imshow(canvas)
            w = im1.shape[1]
            sel = np.flatnonzero(inl)[:: max(1, int(inl.sum()) // 150)]
            for q in sel:
                ax[k].plot([p1[i1[q], 0], p2[i2[q], 0] + w], [p1[i1[q], 1], p2[i2[q], 1]], lw=0.5, c="lime")
            R_gt, t_gt = G.relative_pose(va.R, va.t, vb.R, vb.t)
            eR = G.rotation_error_deg(r[0], R_gt) if r else float("inf")
            et = G.translation_error_deg(r[1], t_gt) if r else float("inf")
            ax[k].set_title(f"{d} + MAGSAC, room frames {i}-{j}: {len(i1)} matches, {int(inl.sum())} inliers "
                            f"(subset drawn); rot err {eR:.2f}°, trans err {et:.2f}°", fontsize=9)
            ax[k].axis("off")
            nums[f"example_room_{i}_{j}_{d}"] = {"matches": int(len(i1)), "inliers": int(inl.sum()), "err_R": eR, "err_t": et}
        fig.tight_layout()
        fig.savefig(FIG / "example_matches.png", dpi=130)
        plt.close(fig)
    except Exception as e:  # data not available: skip the illustration only
        print("example-match figure skipped:", e)

    (RES / "numbers.json").write_text(json.dumps(nums, indent=1, default=float))
    print("tables:", sorted(p.name for p in TAB.glob("*.md")))
    print("figures:", sorted(p.name for p in FIG.glob("*.png")))


if __name__ == "__main__":
    main()
