#!/usr/bin/env python3
"""Smoke test for the INRIA diff-gaussian-rasterization build.

Renders 10k random Gaussians at 256x256 through the repo's rasterizer, then runs backward.
Checks: image finite and non-constant; gradients finite and non-zero for means, colours, opacities.
Writes a JSON object of stats to --out (merged into the env.setup VERIFY block); exit 1 on failure.
"""
import argparse
import json
import math
import sys

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="/content/gaussian-splatting")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--size", type=int, default=256)
    a = ap.parse_args()
    sys.path.insert(0, a.repo)
    from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
    from utils.graphics_utils import getProjectionMatrix

    torch.manual_seed(0)
    dev = "cuda"
    n, size = a.n, a.size
    fov = math.radians(60.0)
    # Camera at the origin looking down +z (COLMAP/OpenCV convention); identity world-to-view.
    view = torch.eye(4, device=dev)
    proj = getProjectionMatrix(znear=0.01, zfar=100.0, fovX=fov, fovY=fov).transpose(0, 1).to(dev)
    full = view.unsqueeze(0).bmm(proj.unsqueeze(0)).squeeze(0)

    kwargs = dict(image_height=size, image_width=size, tanfovx=math.tan(fov / 2), tanfovy=math.tan(fov / 2),
                  bg=torch.zeros(3, device=dev), scale_modifier=1.0, viewmatrix=view, projmatrix=full,
                  sh_degree=0, campos=torch.zeros(3, device=dev), prefiltered=False, debug=False)
    if "antialiasing" in GaussianRasterizationSettings._fields:
        kwargs["antialiasing"] = False
    rast = GaussianRasterizer(raster_settings=GaussianRasterizationSettings(**kwargs))

    xy = (torch.rand(n, 2, device=dev) * 2 - 1) * 1.0
    z = torch.rand(n, 1, device=dev) * 3 + 2
    means3D = torch.cat([xy * z * math.tan(fov / 2) * 0.9, z], 1).requires_grad_(True)
    means2D = torch.zeros_like(means3D, requires_grad=True)
    colors = torch.rand(n, 3, device=dev).requires_grad_(True)
    opac = (torch.rand(n, 1, device=dev) * 0.8 + 0.1).requires_grad_(True)
    scales = torch.full((n, 3), 0.02, device=dev).requires_grad_(True)
    rots = torch.nn.functional.normalize(torch.tensor([[1.0, 0, 0, 0]], device=dev) + 0.1 * torch.randn(n, 4, device=dev))
    rots.requires_grad_(True)

    out = rast(means3D=means3D, means2D=means2D, shs=None, colors_precomp=colors, opacities=opac,
               scales=scales, rotations=rots, cov3D_precomp=None)
    img = out[0] if isinstance(out, (tuple, list)) else out
    loss = (img * torch.linspace(0, 1, size, device=dev)).mean()
    loss.backward()
    torch.cuda.synchronize()

    def gstat(t):
        g = t.grad
        return (g is not None and bool(torch.isfinite(g).all()), 0.0 if g is None else float(g.abs().sum()))

    stats = {
        "smoke_img_shape": list(img.shape),
        "smoke_img_mean": round(float(img.mean()), 6),
        "smoke_img_std": round(float(img.std()), 6),
        "smoke_img_finite": bool(torch.isfinite(img).all()),
        "smoke_visible": int((out[1] > 0).sum()) if isinstance(out, (tuple, list)) else -1,
        "smoke_peak_vram_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1),
    }
    ok = stats["smoke_img_finite"] and stats["smoke_img_std"] > 1e-4
    for name, t in [("means3D", means3D), ("colors", colors), ("opacity", opac)]:
        finite, mag = gstat(t)
        stats[f"smoke_grad_{name}_abs_sum"] = mag
        ok = ok and finite and mag > 0
    stats["smoke_ok"] = bool(ok)
    with open(a.out, "w") as f:
        json.dump(stats, f)
    print(json.dumps(stats))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
