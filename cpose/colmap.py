"""Reader for COLMAP sparse models in binary format (cameras.bin, images.bin, points3D.bin)."""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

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


def read_cameras(path: str | Path) -> dict:
    cams = {}
    with open(path, "rb") as f:
        (n,) = _read(f, "Q")
        for _ in range(n):
            cam_id, model_id, w, h = _read(f, "iiQQ")
            name, n_params = CAMERA_MODELS[model_id]
            cams[cam_id] = {"model": name, "width": w, "height": h, "params": np.array(_read(f, "d" * n_params))}
    return cams


def read_images(path: str | Path) -> dict:
    """image_id -> {name, qvec (w,x,y,z), tvec, camera_id}. Pose is world-to-camera: x_cam = R(q) x_world + t."""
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
            f.seek(24 * n_pts, 1)
            imgs[img_id] = {"name": name.decode("utf-8"), "qvec": np.array([qw, qx, qy, qz]),
                            "tvec": np.array([tx, ty, tz]), "camera_id": cam_id}
    return imgs


def read_points3d(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Returns (xyz (N,3) float64, rgb (N,3) uint8)."""
    xyz, rgb = [], []
    with open(path, "rb") as f:
        (n,) = _read(f, "Q")
        for _ in range(n):
            _pid, x, y, z, r, g, b, _err, track_len = _read(f, "QdddBBBdQ")
            f.seek(8 * track_len, 1)
            xyz.append((x, y, z))
            rgb.append((r, g, b))
    return np.array(xyz, dtype=np.float64).reshape(-1, 3), np.array(rgb, dtype=np.uint8).reshape(-1, 3)


def qvec_to_rotmat(q) -> np.ndarray:
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


# --- writers (tests only) ---
def write_cameras(path, cams: list[dict]):
    inv = {v[0]: k for k, v in CAMERA_MODELS.items()}
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(cams)))
        for c in cams:
            f.write(struct.pack("<iiQQ", c["id"], inv[c["model"]], c["width"], c["height"]))
            f.write(struct.pack("<" + "d" * len(c["params"]), *c["params"]))


def write_images(path, imgs: list[dict]):
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(imgs)))
        for im in imgs:
            f.write(struct.pack("<idddddddi", im["id"], *im["qvec"], *im["tvec"], im["camera_id"]))
            f.write(im["name"].encode("utf-8") + b"\x00")
            f.write(struct.pack("<Q", 1))
            f.write(struct.pack("<ddq", 1.0, 2.0, -1))


def write_points3d(path, xyz, rgb):
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(xyz)))
        for i, (p, c) in enumerate(zip(xyz, rgb)):
            f.write(struct.pack("<QdddBBBdQ", i + 1, *p, *c, 0.5, 2))
            f.write(struct.pack("<iiii", 1, 0, 2, 0))
