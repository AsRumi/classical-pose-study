#!/usr/bin/env python3
"""Write split.json from the pinned INRIA repo's own reader and assert the evaluation protocol.

Asserts: test == sorted(registered names)[::8]; train ∩ test = ∅; train ∪ test = registered;
for every rendered iteration: n renders == n gt == n test; gt size == render size == size predicted
by INRIA's resolution rule from the image file. Exit 1 if any assert fails.
"""
import argparse
import json
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from colmap_bin import read_images_binary  # noqa: E402
from protocol import expected_test_names, predicted_render_size  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="/content/gaussian-splatting")
    ap.add_argument("--data", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--resolution", type=int, default=-1)
    a = ap.parse_args()
    sys.path.insert(0, a.repo)
    from scene.dataset_readers import readColmapSceneInfo

    info = readColmapSceneInfo(a.data, a.images, "", True, False)   # (path, images, depths, eval, train_test_exp)
    train = [c.image_name for c in info.train_cameras]
    test = [c.image_name for c in info.test_cameras]
    registered = [im["name"] for im in read_images_binary(Path(a.data) / "sparse/0/images.bin").values()]

    asserts = {
        "test_is_every_8th_sorted": test == expected_test_names(registered),
        "train_test_disjoint": not (set(train) & set(test)),
        "train_plus_test_is_registered": sorted(train + test) == sorted(registered),
    }
    first_test = Path(a.data) / a.images / test[0]
    with Image.open(first_test) as im:
        orig = im.size
    pred = predicted_render_size(*orig, a.resolution)
    renders = {}
    for it_dir in sorted((Path(a.model) / "test").glob("ours_*")):
        r = sorted((it_dir / "renders").glob("*.png"))
        g = sorted((it_dir / "gt").glob("*.png"))
        rs = Image.open(r[0]).size if r else None
        gs = Image.open(g[0]).size if g else None
        renders[it_dir.name] = {"n_renders": len(r), "n_gt": len(g), "render_size": rs, "gt_size": gs}
        asserts[f"{it_dir.name}_counts"] = len(r) == len(g) == len(test)
        asserts[f"{it_dir.name}_sizes"] = rs is not None and tuple(rs) == tuple(gs) == tuple(pred)
    if not renders:
        asserts["renders_present"] = False

    split = {"n_registered": len(registered), "n_train": len(train), "n_test": len(test),
             "train": train, "test": test,
             "render_index_to_name": {f"{i:05d}.png": n for i, n in enumerate(test)},
             "image_file_size": list(orig), "predicted_render_size": list(pred),
             "renders": renders, "asserts": asserts, "all_ok": all(asserts.values())}
    (Path(a.model) / "split.json").write_text(json.dumps(split, indent=1))
    print(json.dumps({k: v for k, v in split.items() if k not in ("train", "test", "render_index_to_name")}, indent=1))
    return 0 if split["all_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
