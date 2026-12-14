#!/usr/bin/env python3
"""Fly-through video of a trained scene + 12-frame contact sheet. Ends with VERIFY video.<scene>.

python scripts/train/render_video.py --scene room [--iteration N] [--frames 300] [--fps 30] [--width 1280]
                                     [--k K] [--clamp]
Keyframes = every k-th training camera in name (capture) order (k for ~25 keyframes);
centripetal Catmull-Rom positions + SLERP rotations; rendered with the INRIA render();
H.264 yuv420p -> deliverables/videos/<scene>.mp4 and <scene>_contact.png on Drive.
Checks: ffprobe duration >= 8 s and frame count == --frames; mean intensity of sampled frames in
(0.05, 0.95); no two consecutive identical frames; contact sheet written.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "common"))
from camera_path import choose_k, make_path  # noqa: E402
from scene_cfg import load  # noqa: E402
from verify import emit  # noqa: E402


def sync_from_drive(src: Path, dst: Path, what: list[str]):
    for w in what:
        s, d = src / w, dst / w
        if s.exists() and not d.exists():
            d.parent.mkdir(parents=True, exist_ok=True)
            (shutil.copytree if s.is_dir() else shutil.copy2)(s, d)


def ffprobe(path: Path) -> dict:
    out = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries",
                          "stream=nb_read_frames,codec_name,pix_fmt,width,height,r_frame_rate:format=duration",
                          "-of", "json", str(path)], capture_output=True, text=True)
    j = json.loads(out.stdout or "{}")
    st = (j.get("streams") or [{}])[0]
    return {"duration_s": round(float(j.get("format", {}).get("duration", 0)), 3),
            "n_frames": int(st.get("nb_read_frames", 0)), "codec": st.get("codec_name"),
            "pix_fmt": st.get("pix_fmt"), "size": f'{st.get("width")}x{st.get("height")}',
            "fps": st.get("r_frame_rate")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--iteration", type=int)
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--k", type=int, help="keyframe stride (default: ~25 keyframes)")
    ap.add_argument("--clamp", action="store_true", help="clamp positions to the training cameras' bounding box")
    ap.add_argument("--repo", default="/content/gaussian-splatting")
    a = ap.parse_args()
    cfg = load(a.scene)
    it = a.iteration or int(cfg["iterations"])
    drive = Path(os.environ.get("ASKROOM_DRIVE", "/content/drive/MyDrive/askroom"))
    vid_dir = drive / "deliverables" / "videos"
    mp4, contact = vid_dir / f"{a.scene}.mp4", vid_dir / f"{a.scene}_contact.png"
    step = f"video.{a.scene}"

    done = drive / "outputs" / a.scene / "video.json"
    if mp4.exists() and contact.exists() and done.exists() and not (a.k or a.clamp):
        info = json.loads(done.read_text())
        if info["status"] == "PASS":
            print(f"{step} already done on Drive: re-emitting its VERIFY")
            emit(step, info["status"], info["data"])
            return 0

    import imageio.v2 as imageio
    import torch
    sys.path.insert(0, a.repo)
    from gaussian_renderer import render
    from scene.cameras import MiniCam
    from scene.dataset_readers import readColmapSceneInfo
    from scene.gaussian_model import GaussianModel
    from utils.graphics_utils import getProjectionMatrix, getWorld2View2

    work, out = Path(cfg["work_dir"]), Path("/content/outputs") / a.scene
    sync_from_drive(drive / cfg["drive_dir"], work, [cfg["images"], "sparse"])
    ply = out / "point_cloud" / f"iteration_{it}" / "point_cloud.ply"
    sync_from_drive(drive / "outputs" / a.scene, out, [f"point_cloud/iteration_{it}/point_cloud.ply"])
    if not ply.exists():
        emit(step, "FAIL", {"error": f"missing {ply}"})
        return 1

    info = readColmapSceneInfo(str(work), cfg["images"], "", True, False)
    cams = sorted(info.train_cameras, key=lambda c: c.image_name)
    c2ws = np.stack([np.linalg.inv(getWorld2View2(c.R, c.T)) for c in cams]).astype(np.float64)
    k = a.k or choose_k(len(cams))
    path = make_path(c2ws, a.frames, k, clamp=a.clamp)
    W = a.width
    H = int(round(W * cams[0].height / cams[0].width / 2) * 2)
    fovx = float(cams[0].FovX)
    fovy = float(2 * np.arctan(np.tan(fovx / 2) * H / W))

    gs = GaussianModel(3)
    gs.load_ply(str(ply))
    pipe = SimpleNamespace(convert_SHs_python=False, compute_cov3D_python=False, debug=False, antialiasing=False)
    bg = torch.zeros(3, device="cuda")
    proj = getProjectionMatrix(znear=0.01, zfar=100.0, fovX=fovx, fovY=fovy).transpose(0, 1).cuda()

    tmp = out / "video_tmp.mp4"
    out.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(str(tmp), fps=a.fps, codec="libx264", pixelformat="yuv420p", quality=8,
                                macro_block_size=2)
    means, dup, prev, frames_keep = [], 0, None, {}
    keep_idx = set(np.linspace(0, a.frames - 1, 12).round().astype(int).tolist())
    with torch.no_grad():
        for i, c2w in enumerate(path):
            w2c = np.linalg.inv(c2w).astype(np.float32)
            wv = torch.tensor(w2c).transpose(0, 1).cuda()
            full = wv.unsqueeze(0).bmm(proj.unsqueeze(0)).squeeze(0)
            cam = MiniCam(W, H, fovy, fovx, 0.01, 100.0, wv, full)
            img = render(cam, gs, pipe, bg)["render"].clamp(0, 1)
            frame = (img.permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
            writer.append_data(frame)
            if prev is not None and np.array_equal(prev, frame):
                dup += 1
            prev = frame
            if i % 10 == 0:
                means.append(float(frame.mean()) / 255)
            if i in keep_idx:
                frames_keep[i] = frame
    writer.close()
    vid_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(tmp, mp4)

    ks = sorted(frames_keep)
    th = [frames_keep[j][::4, ::4] for j in ks]
    rows = [np.concatenate(th[r * 4:(r + 1) * 4], axis=1) for r in range(3)]
    imageio.imwrite(str(out / "contact.png"), np.concatenate(rows, axis=0))
    shutil.copy2(out / "contact.png", contact)

    pr = ffprobe(mp4)
    d = {**pr, "frames_expected": a.frames, "k": k, "n_keyframes": len(c2ws[::k]), "clamp": a.clamp,
         "iteration": it, "mean_intensity_min": round(min(means), 4), "mean_intensity_max": round(max(means), 4),
         "consecutive_duplicates": dup, "contact_sheet": contact.exists(), "mp4": str(mp4.relative_to(drive))}
    ok = (pr["duration_s"] >= 8 and pr["n_frames"] == a.frames and 0.05 < min(means) and max(means) < 0.95
          and dup == 0 and contact.exists())
    status = "PASS" if ok else "FAIL"
    rec = {"status": status, "data": d}
    (out / "video.json").write_text(json.dumps(rec, indent=1))
    (drive / "outputs" / a.scene).mkdir(parents=True, exist_ok=True)
    shutil.copy2(out / "video.json", drive / "outputs" / a.scene / "video.json")
    emit(step, status, d)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
