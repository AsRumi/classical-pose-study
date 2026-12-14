"""Scene loading: images in capture (name) order, per-image intrinsics and reference poses from COLMAP."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from .colmap import qvec_to_rotmat, read_cameras, read_images, read_points3d

SCENES = {"room": "images_2", "counter": "images_2", "teatime": "images"}


@dataclass
class View:
    name: str
    path: Path
    K: np.ndarray   # 3x3 intrinsics at the image file's resolution
    R: np.ndarray   # world-to-camera rotation
    t: np.ndarray   # world-to-camera translation

    @property
    def center(self) -> np.ndarray:
        return -self.R.T @ self.t


@dataclass
class Scene:
    name: str
    views: list[View]
    image_size: tuple[int, int]
    points_xyz: np.ndarray
    points_rgb: np.ndarray

    @property
    def extent(self) -> float:
        """Scale reference: median distance from camera centers to their centroid."""
        c = np.stack([v.center for v in self.views])
        return float(np.median(np.linalg.norm(c - c.mean(0), axis=1)))


def intrinsics(cam: dict, img_w: int, img_h: int) -> np.ndarray:
    """Pinhole K scaled from the COLMAP camera size to the image file size (e.g. Mip-NeRF 360 images_2)."""
    p = cam["params"]
    if cam["model"] == "PINHOLE":
        fx, fy, cx, cy = p
    elif cam["model"] == "SIMPLE_PINHOLE":
        fx = fy = p[0]
        cx, cy = p[1], p[2]
    else:
        raise ValueError(f"camera model {cam['model']} is not undistorted (PINHOLE/SIMPLE_PINHOLE expected)")
    sx, sy = img_w / cam["width"], img_h / cam["height"]
    return np.array([[fx * sx, 0, cx * sx], [0, fy * sy, cy * sy], [0, 0, 1.0]])


def load_scene(data_root: str | Path, name: str, images_dir: str | None = None) -> Scene:
    root = Path(data_root) / name
    images_dir = images_dir or SCENES[name]
    cams = read_cameras(root / "sparse/0/cameras.bin")
    imgs = read_images(root / "sparse/0/images.bin")
    first = next(iter(sorted(imgs.values(), key=lambda r: r["name"])))
    with Image.open(root / images_dir / first["name"]) as im:
        w, h = im.size
    views = []
    for rec in sorted(imgs.values(), key=lambda r: r["name"]):
        views.append(View(rec["name"], root / images_dir / rec["name"],
                          intrinsics(cams[rec["camera_id"]], w, h),
                          qvec_to_rotmat(rec["qvec"]), rec["tvec"].astype(np.float64)))
    xyz, rgb = read_points3d(root / "sparse/0/points3D.bin")
    return Scene(name, views, (w, h), xyz, rgb)
