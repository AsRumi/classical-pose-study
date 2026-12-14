import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "train"))
import protocol as P  # noqa: E402

ROOM = {"psnr": {"ref": 30.63, "pass_abs": 1.0, "warn_abs": 2.0},
        "ssim": {"ref": 0.914, "pass_abs": 0.01, "warn_abs": 0.02},
        "lpips": {"pass_range": [0.19, 0.30], "warn_max": 0.33, "never_fail": True}}
TEA = {"warn_if_test_psnr_below": 22.0, "warn_if_train_test_gap_above": 6.0}


def test_split_every_8th_sorted():
    names = [f"img_{i:03d}.jpg" for i in range(20)][::-1]
    assert P.expected_test_names(names) == ["img_000.jpg", "img_008.jpg", "img_016.jpg"]


def test_predicted_size():
    assert P.predicted_render_size(1557, 1038) == (1557, 1038)       # room images_2: untouched
    assert P.predicted_render_size(1600, 900) == (1600, 900)
    assert P.predicted_render_size(3200, 1800) == (1600, 900)
    assert P.predicted_render_size(1988, 1118) == (1600, 899)        # int() truncation as in loadCam
    assert P.predicted_render_size(1000, 500, 2) == (500, 250)


def test_room_flags():
    assert P.benchmark_flags({"PSNR": 31.43, "SSIM": 0.917, "LPIPS": 0.287}, ROOM)[0] == "PASS"
    o, d = P.benchmark_flags({"PSNR": 29.2, "SSIM": 0.90, "LPIPS": 0.25}, ROOM)
    assert o == "WARN" and d["psnr"] == "WARN" and d["ssim"] == "WARN"
    assert P.benchmark_flags({"PSNR": 28.0, "SSIM": 0.914, "LPIPS": 0.25}, ROOM)[0] == "FAIL"
    o, d = P.benchmark_flags({"PSNR": 30.6, "SSIM": 0.914, "LPIPS": 0.40}, ROOM)
    assert o == "WARN" and d["lpips"] == "WARN"                      # LPIPS never FAILs alone


def test_teatime_flags():
    assert P.benchmark_flags({"PSNR": 25.0, "SSIM": 0.8, "LPIPS": 0.2}, TEA, train_psnr=28.0)[0] == "PASS"
    o, d = P.benchmark_flags({"PSNR": 21.0, "SSIM": 0.8, "LPIPS": 0.2}, TEA, train_psnr=28.0)
    assert o == "WARN" and d["gap"] == "WARN" and d["psnr_min"] == "WARN"


def test_own_room_no_flags():
    assert P.benchmark_flags({"PSNR": 20.0, "SSIM": 0.7, "LPIPS": 0.4}, {}) == ("PASS", {})
