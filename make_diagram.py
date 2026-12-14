#!/usr/bin/env python3
"""Method overview diagram -> figures/method_overview.png (pure drawing, no data)."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

OUT = Path(__file__).resolve().parent / "figures" / "method_overview.png"


def box(ax, x, y, w, h, text, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec="0.25", lw=1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.2)


def arrow(ax, x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=10, lw=1, color="0.25"))


def main():
    fig, ax = plt.subplots(figsize=(10, 3.3))
    ax.set_xlim(0, 10.6)
    ax.set_ylim(0, 3.4)
    ax.axis("off")
    pipe, ref, ev = "#dbe9f6", "#e8e8e8", "#fde9d0"
    # classical pipeline (top row)
    box(ax, 0.05, 2.2, 1.55, 0.9, "Image pair\n$(I_i, I_{i+g})$\nframe gap $g$", pipe)
    box(ax, 1.95, 2.2, 1.6, 0.9, "Detector\nSIFT / ORB /\nAKAZE / BRISK", pipe)
    box(ax, 3.9, 2.2, 1.6, 0.9, "kNN matching\n+ ratio test\n(0.8)", pipe)
    box(ax, 5.85, 2.2, 1.75, 0.9, "Essential matrix\nRANSAC / MAGSAC++\n(1 px, p = 0.999)", pipe)
    box(ax, 7.95, 2.2, 1.45, 0.9, "recoverPose\n$\\hat R, \\hat t$", pipe)
    for x0, x1 in [(1.6, 1.95), (3.55, 3.9), (5.5, 5.85), (7.6, 7.95)]:
        arrow(ax, x0, 2.65, x1, 2.65)
    # reference (bottom-left)
    box(ax, 0.05, 0.25, 2.3, 1.0, "COLMAP reference\nposes $R_k, t_k$, intrinsics $K$,\nsparse points $\\mathcal{P}$", ref)
    # evaluation (bottom)
    box(ax, 2.75, 0.25, 2.35, 1.0, "E1  Two-view pose error\n$e_R$, $e_t$ (sign-free), pose AUC\nbaseline-normalised validity", ev)
    box(ax, 5.35, 0.25, 2.55, 1.0, "E2  Triangulation vs. $\\mathcal{P}$\nest. pose vs. reference pose\n(isolates pose from matches)", ev)
    box(ax, 8.15, 0.25, 2.4, 1.0, "E3  Chained rotations\ndrift + catastrophic steps\n(no bundle adjustment)", ev)
    box(ax, 9.6, 2.2, 0.95, 0.9, "Internal\nstats:\ninliers,\nreproj.", "#f3f3f3")
    arrow(ax, 9.4, 2.65, 9.6, 2.65)
    for x in (3.9, 6.6, 9.3):
        arrow(ax, 8.65 if x == 9.3 else 8.65, 2.2, x, 1.25)
    arrow(ax, 2.35, 0.75, 2.75, 0.75)
    ax.text(0.05, 3.25, "Classical two-view pipeline (evaluated)", fontsize=8.5, weight="bold", color="#1f4e79")
    ax.text(0.05, 1.38, "Reference-based evaluation protocol (ours)", fontsize=8.5, weight="bold", color="#9c5700")
    fig.tight_layout()
    fig.savefig(OUT, dpi=200)
    print(OUT)


if __name__ == "__main__":
    main()
