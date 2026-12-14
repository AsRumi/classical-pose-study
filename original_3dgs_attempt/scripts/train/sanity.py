#!/usr/bin/env python3
"""Compare a scene's metrics with configs/scenes.yaml and emit VERIFY eval.<scene>.

Reads <model>/results.json (INRIA metrics.py), split.json (dump_split.py) and train.log.
Status: FAIL if metrics for the first test iteration or the final iteration are missing or the split
asserts failed; otherwise PASS. The sanity flag (PASS/WARN/FAIL vs. reference numbers) is reported
as `flag` and written to sanity.json.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from protocol import benchmark_flags  # noqa: E402
from scene_cfg import load  # noqa: E402
from train_summary import parse_log  # noqa: E402
from verify import emit  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--model", required=True)
    a = ap.parse_args()
    cfg = load(a.scene)
    m = Path(a.model)
    final, first = int(cfg["iterations"]), int(cfg["test_iterations"][0])
    d, ok = {}, True
    res = json.loads((m / "results.json").read_text()) if (m / "results.json").exists() else {}
    for it in sorted({first, final}):
        r = res.get(f"ours_{it}")
        if not r:
            d[f"missing_{it}"] = "no metrics"
            ok = False
            continue
        for k in ("PSNR", "SSIM", "LPIPS"):
            d[f"{k.lower()}_{it}"] = round(float(r[k]), 4)
    split = json.loads((m / "split.json").read_text()) if (m / "split.json").exists() else {}
    d["n_train"], d["n_test"] = split.get("n_train"), split.get("n_test")
    d["split_asserts"] = "all pass" if split.get("all_ok") else {k: v for k, v in split.get("asserts", {}).items() if not v} or "missing"
    ok = ok and bool(split.get("all_ok"))
    d["render_size"] = "x".join(map(str, split.get("predicted_render_size", []))) or None

    evals = parse_log((m / "train.log").read_text(errors="replace")) if (m / "train.log").exists() else {}
    train_psnr = evals.get((final, "train"), (None, None))[1]
    flag, detail = "n/a", {}
    if ok and res.get(f"ours_{final}") and (cfg.get("flags") or {}):
        flag, detail = benchmark_flags(res[f"ours_{final}"], cfg["flags"], train_psnr)
    d["flag"] = flag
    d.update({f"flag_{k}": v for k, v in detail.items()})
    refs = (cfg.get("refs") or {}).get("paper")
    if refs:
        d["ref_paper"] = f'{refs["psnr"]}/{refs["ssim"]}/{refs["lpips"]}'
    (m / "sanity.json").write_text(json.dumps({"flag": flag, "detail": detail, "train_psnr_final": train_psnr}, indent=1))
    status = "PASS" if ok else "FAIL"
    emit(f"eval.{a.scene}", status, d)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
