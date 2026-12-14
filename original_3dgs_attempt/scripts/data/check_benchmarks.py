#!/usr/bin/env python3
"""Check the benchmark scenes on Drive and emit VERIFY data.benchmarks.

room / counter: number of files in images_2 == number of images in sparse/0/images.bin, every registered
                name present; image size printed.
teatime:        number of files in images == registered count; sparse/0 camera model printed;
                label JSON count > 0.
For each scene the sha256 of its file list (relative path + size) is saved to <data>/<scene>.filelist.sha256.
room and teatime are required (FAIL); counter is the backup (WARN if missing).
"""
import argparse
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from colmap_bin import read_cameras_binary, read_images_binary  # noqa: E402
from verify import emit  # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png"}


def image_size(p: Path):
    from PIL import Image
    with Image.open(p) as im:
        return im.size  # (w, h)


def filelist_hash(scene_dir: Path) -> str:
    lines = sorted(f"{p.relative_to(scene_dir).as_posix()}\t{p.stat().st_size}"
                   for p in scene_dir.rglob("*") if p.is_file() and not p.name.endswith(".sha256"))
    text = "\n".join(lines) + "\n"
    (scene_dir.parent / f"{scene_dir.name}.filelist.sha256").write_text(
        hashlib.sha256(text.encode()).hexdigest() + "\n" + text, encoding="utf-8")
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def check_scene(name: str, scene_dir: Path, images: str, out: dict) -> bool:
    img_dir, sp = scene_dir / images, scene_dir / "sparse" / "0"
    if not (img_dir.is_dir() and (sp / "images.bin").is_file() and (sp / "cameras.bin").is_file()):
        out[f"{name}_error"] = f"missing {images}/ or sparse/0/*.bin under {scene_dir}"
        return False
    files = sorted(p.name for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXT)
    reg = sorted(im["name"] for im in read_images_binary(sp / "images.bin").values())
    cams = read_cameras_binary(sp / "cameras.bin")
    missing = sorted(set(reg) - set(files))
    w, h = image_size(img_dir / files[0]) if files else (0, 0)
    out.update({f"{name}_n_images": len(files), f"{name}_n_registered": len(reg),
                f"{name}_missing_registered": len(missing), f"{name}_image_size": f"{w}x{h}",
                f"{name}_camera_models": ",".join(sorted({c["model"] for c in cams.values()})),
                f"{name}_camera_size": ",".join(sorted({f'{c["width"]}x{c["height"]}' for c in cams.values()})),
                f"{name}_filelist_sha256": filelist_hash(scene_dir)})
    ok = len(files) == len(reg) and not missing and len(reg) > 0
    if not ok:
        out[f"{name}_error"] = f"count mismatch or missing files (e.g. {missing[:3]})"
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="askroom/data directory")
    a = ap.parse_args()
    data = Path(a.data)
    out, status = {}, "PASS"
    if not check_scene("room", data / "room", "images_2", out):
        status = "FAIL"
    if not check_scene("teatime", data / "teatime", "images", out):
        status = "FAIL"
    labels = sorted((data / "label" / "teatime").glob("*.json")) if (data / "label" / "teatime").is_dir() else []
    out["teatime_label_json"] = len(labels)
    if not labels:
        status, out["teatime_label_error"] = "FAIL", "no label JSON under data/label/teatime"
    if (data / "counter").exists():
        if not check_scene("counter", data / "counter", "images_2", out) and status == "PASS":
            status = "WARN"
    else:
        out["counter"] = "absent (backup only)"
        if status == "PASS":
            status = "WARN"
    emit("data.benchmarks", status, out)
    return 1 if status == "FAIL" else 0


if __name__ == "__main__":
    sys.exit(main())
