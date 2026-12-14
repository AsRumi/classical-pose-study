"""Evaluation-protocol rules shared by dump_split.py and sanity.py (pure functions, unit-tested)."""
from __future__ import annotations


def expected_test_names(registered_names: list[str], hold: int = 8) -> list[str]:
    """INRIA --eval split: every `hold`-th registered image in sorted name order (index % hold == 0)."""
    return [n for i, n in enumerate(sorted(registered_names)) if i % hold == 0]


def predicted_render_size(orig_w: int, orig_h: int, resolution: int = -1) -> tuple[int, int]:
    """Size INRIA's loadCam gives an image (resolution_scale 1). -1: shrink to 1600 px width if wider."""
    if resolution in (1, 2, 4, 8):
        return round(orig_w / resolution), round(orig_h / resolution)
    if resolution == -1:
        scale = orig_w / 1600 if orig_w > 1600 else 1.0
    else:
        scale = orig_w / resolution
    return int(orig_w / scale), int(orig_h / scale)


def _band(value: float, ref: float, pass_abs: float, warn_abs: float) -> str:
    d = abs(value - ref)
    return "PASS" if d <= pass_abs else ("WARN" if d <= warn_abs else "FAIL")


def worst(flags: list[str]) -> str:
    order = {"PASS": 0, "WARN": 1, "FAIL": 2}
    return max(flags, key=lambda f: order[f]) if flags else "PASS"


def benchmark_flags(metrics: dict, flags_cfg: dict, train_psnr: float | None = None) -> tuple[str, dict]:
    """metrics: {"PSNR", "SSIM", "LPIPS"} at the final iteration. Returns (overall, per-metric detail)."""
    detail = {}
    if "psnr" in flags_cfg:  # reference-number scenes (room, counter)
        c = flags_cfg["psnr"]
        detail["psnr"] = _band(metrics["PSNR"], c["ref"], c["pass_abs"], c["warn_abs"])
        detail["psnr_delta"] = round(metrics["PSNR"] - c["ref"], 4)
        c = flags_cfg["ssim"]
        detail["ssim"] = _band(metrics["SSIM"], c["ref"], c["pass_abs"], c["warn_abs"])
        detail["ssim_delta"] = round(metrics["SSIM"] - c["ref"], 4)
        c = flags_cfg["lpips"]
        lo, hi = c["pass_range"]
        lp = metrics["LPIPS"]
        detail["lpips"] = "PASS" if lo <= lp <= hi else "WARN"  # never FAIL on its own
        if lp > c["warn_max"]:
            detail["lpips_note"] = f"above warn_max {c['warn_max']}"
    if "warn_if_test_psnr_below" in flags_cfg:  # teatime-style checks
        detail["psnr_min"] = "WARN" if metrics["PSNR"] < flags_cfg["warn_if_test_psnr_below"] else "PASS"
        if train_psnr is not None:
            gap = train_psnr - metrics["PSNR"]
            detail["train_test_gap_db"] = round(gap, 4)
            detail["gap"] = "WARN" if gap > flags_cfg["warn_if_train_test_gap_above"] else "PASS"
    overall = worst([v for k, v in detail.items() if v in ("PASS", "WARN", "FAIL")])
    return overall, detail
