import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "common"))
import verify  # noqa: E402


DATA = {"psnr_30k": 30.6312, "n_test": 38, "gpu": "Tesla T4", "wheels": "cached",
        "split_ok": True, "vram_peak_gb": 9.87, "sizes": [1557, 1038], "neg": -1.5e-3}


def test_round_trip(tmp_path, capsys):
    rec = verify.emit("eval.room", "PASS", DATA, out_dir=tmp_path)
    printed = capsys.readouterr().out
    blocks = verify.parse_blocks("noise before\n" + printed + "noise after\n")
    assert len(blocks) == 1
    b = blocks[0]
    assert b["step"] == "eval.room" and b["status"] == "PASS"
    assert b["data"] == DATA
    on_disk = json.loads((tmp_path / "eval.room.json").read_text())
    assert on_disk["data"] == DATA == rec["data"]
    assert on_disk["status"] == "PASS"


def test_block_shape():
    text = verify.format_block("x.y", "WARN", {"a": 1})
    lines = text.splitlines()
    assert lines[0] == "=== VERIFY x.y ===" and lines[1] == "status: WARN"
    assert lines[-1] == "=== END VERIFY ==="


def test_rejects_bad_status_and_keys():
    with pytest.raises(ValueError):
        verify.format_block("s", "OK")
    with pytest.raises(ValueError):
        verify.format_block("s", "PASS", {"a:b": 1})
    with pytest.raises(ValueError):
        verify.parse_blocks("=== VERIFY s ===\nk: 1\n=== END VERIFY ===")


def test_cli_round_trip(tmp_path):
    out = subprocess.run(
        [sys.executable, str(ROOT / "scripts/common/verify.py"), "emit", "--step", "env.setup",
         "--status", "PASS", "--out-dir", str(tmp_path), "--kv", "wheels=built", "smoke_std=0.123",
         "torch=2.11.0+cu126"],
        capture_output=True, text=True, check=True).stdout
    b = verify.parse_blocks(out)[0]
    assert b["data"] == {"wheels": "built", "smoke_std": 0.123, "torch": "2.11.0+cu126"}
    assert json.loads((tmp_path / "env.setup.json").read_text())["data"] == b["data"]
