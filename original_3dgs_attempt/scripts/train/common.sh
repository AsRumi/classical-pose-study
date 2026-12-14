# Shared variables and helpers for the per-scene Colab scripts. Source it: . scripts/train/common.sh <scene>
# Sets: SCENE REPO_DIR GS_DIR DATA_DRIVE WORK IMAGES ITERS TEST_ITERS SAVE_ITERS CKPT_ITERS KIND OUT OUT_DRIVE
set -uo pipefail
SCENE="$1"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export ASKROOM_DRIVE="${ASKROOM_DRIVE:-/content/drive/MyDrive/askroom}"
export ASKROOM_STATUS_DIR="${ASKROOM_STATUS_DIR:-$ASKROOM_DRIVE/status}"
GS_DIR=/content/gaussian-splatting
cfg() { python "$REPO_DIR/scripts/common/scene_cfg.py" "$SCENE" "$1"; }
DATA_DRIVE="$ASKROOM_DRIVE/$(cfg drive_dir)"
WORK="$(cfg work_dir)"
IMAGES="$(cfg images)"
ITERS="$(cfg iterations)"
TEST_ITERS="$(cfg test_iterations)"
SAVE_ITERS="$(cfg save_iterations)"
CKPT_ITERS="$(cfg checkpoint_iterations)"
KIND="$(cfg kind)"
OUT="/content/outputs/$SCENE"
OUT_DRIVE="$ASKROOM_DRIVE/outputs/$SCENE"
FIRST_TEST_ITER="${TEST_ITERS%% *}"

need_env() {  # the INRIA repo + extensions must be installed in this runtime (cell B)
  python -c "import diff_gaussian_rasterization, simple_knn._C" 2>/dev/null && [ -f "$GS_DIR/train.py" ] || {
    echo "3DGS environment missing in this runtime: run cell B (setup_3dgs.sh) first"; return 1; }
}

fetch_data() {  # Drive scene -> local disk (images dir + sparse only)
  [ -d "$DATA_DRIVE/$IMAGES" ] && [ -f "$DATA_DRIVE/sparse/0/images.bin" ] || {
    echo "scene data missing on Drive: $DATA_DRIVE/{$IMAGES,sparse/0}"; return 1; }
  mkdir -p "$WORK"
  rsync -a "$DATA_DRIVE/$IMAGES" "$DATA_DRIVE/sparse" "$WORK/" || return 1
  echo "data: $(ls "$WORK/$IMAGES" | wc -l) images in $WORK/$IMAGES"
}

fetch_outputs() {  # Drive model dir -> local (optionally without checkpoints)
  mkdir -p "$OUT"
  [ -d "$OUT_DRIVE" ] || return 0
  if [ "${1:-}" = "--no-ckpt" ]; then rsync -a --exclude 'chkpnt*.pth' "$OUT_DRIVE/" "$OUT/"
  else rsync -a "$OUT_DRIVE/" "$OUT/"; fi
}

push_outputs() { mkdir -p "$OUT_DRIVE"; rsync -a "$OUT/" "$OUT_DRIVE/"; }

final_ply() { echo "$OUT/point_cloud/iteration_$ITERS/point_cloud.ply"; }
