#!/usr/bin/env python3
"""Summarise a training run from its model dir and emit VERIFY train.<scene>.

Reads train.log ("[ITER n] Evaluating test|train: L1 x PSNR y"), vram.log (MiB every 15 s),
train_sessions.txt (seconds per session), eta_probe.txt, and the ply headers.
PASS: final iteration reached, ply at the first test iteration and the final one exist, test PSNR parsed.
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from verify import emit  # noqa: E402

EVAL_RE = re.compile(r"\[ITER (\d+)\] Evaluating (test|train): L1 ([0-9.eE+-]+) PSNR ([0-9.eE+-]+)")


def ply_vertices(p: Path):
    if not p.is_file():
        return None
    with open(p, "rb") as f:
        for _ in range(50):
            line = f.readline().decode("ascii", "replace").strip()
            if line.startswith("element vertex"):
                return int(line.split()[-1])
            if line == "end_header":
                break
    return None


def parse_log(text: str) -> dict:
    out = {}
    for it, split, l1, psnr in EVAL_RE.findall(text):
        out[(int(it), split)] = (float(l1), float(psnr))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--iterations", type=int, required=True)
    ap.add_argument("--exit-code", type=int, default=0)
    a = ap.parse_args()
    m = Path(a.model)
    log = (m / "train.log").read_text(errors="replace") if (m / "train.log").exists() else ""
    evals = parse_log(log)
    d = {"train_py_exit": a.exit_code, "iterations_target": a.iterations}

    plys = sorted(int(p.name.split("_")[1]) for p in (m / "point_cloud").glob("iteration_*") if (p / "point_cloud.ply").is_file()) \
        if (m / "point_cloud").is_dir() else []
    d["ply_iterations"] = plys
    final_ply = m / "point_cloud" / f"iteration_{a.iterations}" / "point_cloud.ply"
    d["n_gaussians_final"] = ply_vertices(final_ply)
    test_iters = sorted({it for it, s in evals if s == "test"})
    for it in test_iters:
        d[f"psnr_test_{it}"] = round(evals[(it, "test")][1], 4)
        if (it, "train") in evals:
            d[f"psnr_train5_{it}"] = round(evals[(it, "train")][1], 4)
    reached = a.iterations in plys
    d["reached_final"] = reached
    if "Killed" in log[-5000:] or "CUDA out of memory" in log[-20000:] or "OutOfMemoryError" in log[-20000:]:
        d["error_hint"] = "OOM/killed in log tail"

    vram = [int(x) for x in re.findall(r"^\s*(\d+)\s*$", (m / "vram.log").read_text(), re.M)] if (m / "vram.log").exists() else []
    d["peak_vram_gb"] = round(max(vram) / 1024, 2) if vram else None
    sessions = []
    if (m / "train_sessions.txt").exists():
        for line in (m / "train_sessions.txt").read_text().splitlines():
            parts = line.split()
            if parts and parts[0].isdigit():
                sessions.append((int(parts[0]), parts[1] if len(parts) > 1 else "none", " ".join(parts[2:])))
    d["train_min_total"] = round(sum(s[0] for s in sessions) / 60, 1) if sessions else None
    d["sessions"] = len(sessions)
    d["resumed_from"] = [s[1] for s in sessions]
    d["extra_args"] = sorted({s[2] for s in sessions if s[2]}) or "none"
    d["eta_probe"] = (m / "eta_probe.txt").read_text().strip() if (m / "eta_probe.txt").exists() else "n/a"

    ok = reached and (a.iterations in test_iters) and len(plys) >= 2 and d["n_gaussians_final"]
    status = "PASS" if ok else "FAIL"
    (m / "train_summary.json").write_text(json.dumps({"status": status, **d}, indent=2))
    emit(f"train.{a.scene}", status, d)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
