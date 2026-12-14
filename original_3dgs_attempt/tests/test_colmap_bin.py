import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "common"))
import colmap_bin as cb  # noqa: E402


def test_round_trip(tmp_path):
    cams = [{"id": 1, "model": "PINHOLE", "width": 1557, "height": 1038, "params": [1000.0, 1001.0, 778.5, 519.0]},
            {"id": 2, "model": "OPENCV", "width": 1600, "height": 900, "params": [1.0] * 8}]
    imgs = [{"id": 3, "qvec": [1, 0, 0, 0], "tvec": [0.1, 0.2, 0.3], "camera_id": 1, "name": "DSCF4667.JPG",
             "points2D": [(1.5, 2.5, 7), (3.0, 4.0, -1)]},
            {"id": 9, "qvec": [0.5, 0.5, 0.5, 0.5], "tvec": [0, 0, 0], "camera_id": 2, "name": "frame_00001.jpg"}]
    cb.write_cameras_binary(tmp_path / "cameras.bin", cams)
    cb.write_images_binary(tmp_path / "images.bin", imgs)
    rc = cb.read_cameras_binary(tmp_path / "cameras.bin")
    ri = cb.read_images_binary(tmp_path / "images.bin", with_points=True)
    assert rc[1]["model"] == "PINHOLE" and rc[1]["width"] == 1557 and rc[1]["params"][2] == 778.5
    assert rc[2]["model"] == "OPENCV" and len(rc[2]["params"]) == 8
    assert sorted(i["name"] for i in ri.values()) == ["DSCF4667.JPG", "frame_00001.jpg"]
    assert ri[3]["num_points2D"] == 2 and ri[3]["points2D"][1] == (3.0, 4.0, -1)
    assert ri[9]["num_points2D"] == 0 and ri[9]["camera_id"] == 2
