"""Minimal reader for COLMAP sparse models in binary format (cameras.bin, images.bin).

Format as documented by COLMAP (src/colmap/scene/reconstruction_io.cc), stable across versions.
"""
from __future__ import annotations

import struct
from pathlib import Path

# model_id -> (name, number of params)
CAMERA_MODELS = {
    0: ("SIMPLE_PINHOLE", 3), 1: ("PINHOLE", 4), 2: ("SIMPLE_RADIAL", 4), 3: ("RADIAL", 5),
    4: ("OPENCV", 8), 5: ("OPENCV_FISHEYE", 8), 6: ("FULL_OPENCV", 12), 7: ("FOV", 5),
    8: ("SIMPLE_RADIAL_FISHEYE", 4), 9: ("RADIAL_FISHEYE", 5), 10: ("THIN_PRISM_FISHEYE", 12),
}


def _read(f, fmt):
    size = struct.calcsize("<" + fmt)
    data = f.read(size)
    if len(data) != size:
        raise ValueError("truncated COLMAP binary file")
    return struct.unpack("<" + fmt, data)


def read_cameras_binary(path: str | Path) -> dict:
    cams = {}
    with open(path, "rb") as f:
        (n,) = _read(f, "Q")
        for _ in range(n):
            cam_id, model_id, w, h = _read(f, "iiQQ")
            name, n_params = CAMERA_MODELS[model_id]
            params = _read(f, "d" * n_params)
            cams[cam_id] = {"id": cam_id, "model": name, "width": w, "height": h, "params": list(params)}
    return cams


def read_images_binary(path: str | Path, with_points: bool = False) -> dict:
    imgs = {}
    with open(path, "rb") as f:
        (n,) = _read(f, "Q")
        for _ in range(n):
            img_id, qw, qx, qy, qz, tx, ty, tz, cam_id = _read(f, "idddddddi")
            name = bytearray()
            while (c := f.read(1)) != b"\x00":
                if not c:
                    raise ValueError("truncated image name")
                name += c
            (n_pts,) = _read(f, "Q")
            raw = f.read(24 * n_pts)
            if len(raw) != 24 * n_pts:
                raise ValueError("truncated points2D")
            rec = {"id": img_id, "qvec": [qw, qx, qy, qz], "tvec": [tx, ty, tz], "camera_id": cam_id,
                   "name": name.decode("utf-8"), "num_points2D": n_pts}
            if with_points:
                rec["points2D"] = [struct.unpack_from("<ddq", raw, 24 * i) for i in range(n_pts)]
            imgs[img_id] = rec
    return imgs


# --- writers (used by tests only) ---
def write_cameras_binary(path, cams: list[dict]):
    inv = {v[0]: k for k, v in CAMERA_MODELS.items()}
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(cams)))
        for c in cams:
            f.write(struct.pack("<iiQQ", c["id"], inv[c["model"]], c["width"], c["height"]))
            f.write(struct.pack("<" + "d" * len(c["params"]), *c["params"]))


def write_images_binary(path, imgs: list[dict]):
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(imgs)))
        for im in imgs:
            f.write(struct.pack("<idddddddi", im["id"], *im["qvec"], *im["tvec"], im["camera_id"]))
            f.write(im["name"].encode("utf-8") + b"\x00")
            pts = im.get("points2D", [])
            f.write(struct.pack("<Q", len(pts)))
            for x, y, pid in pts:
                f.write(struct.pack("<ddq", x, y, pid))
