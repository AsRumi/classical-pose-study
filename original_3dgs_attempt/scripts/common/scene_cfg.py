#!/usr/bin/env python3
"""Read one scene's config from configs/scenes.yaml (defaults merged in).

python scripts/common/scene_cfg.py <scene> [key]
  no key  -> prints the merged config as JSON
  key     -> prints the value (lists space-separated) — for use in bash
Exits 3 if the scene is unknown.
"""
import json
import sys
from pathlib import Path

import yaml

CFG = Path(__file__).resolve().parents[2] / "configs" / "scenes.yaml"


def load(scene: str) -> dict:
    doc = yaml.safe_load(CFG.read_text(encoding="utf-8"))
    if scene not in doc["scenes"]:
        raise KeyError(scene)
    merged = dict(doc.get("defaults", {}))
    merged.update(doc["scenes"][scene])
    merged["name"] = scene
    return merged


def main(argv):
    if not argv:
        print(__doc__)
        return 2
    try:
        cfg = load(argv[0])
    except KeyError:
        print(f"unknown scene {argv[0]!r}", file=sys.stderr)
        return 3
    if len(argv) == 1:
        print(json.dumps(cfg))
        return 0
    val = cfg.get(argv[1], "")
    if isinstance(val, list):
        print(" ".join(str(v) for v in val))
    elif isinstance(val, bool):
        print("true" if val else "false")
    elif isinstance(val, dict):
        print(json.dumps(val))
    else:
        print(val)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
