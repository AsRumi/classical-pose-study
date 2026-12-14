#!/usr/bin/env bash
# Evaluate a trained scene with the official INRIA render.py + metrics.py (LPIPS-VGG). Idempotent.
#   bash scripts/train/eval_scene.sh <scene>
# renders test views at the first test iteration and the final one -> metrics.py -> split.json + asserts
# -> sanity flag vs. configs/scenes.yaml -> ply copied to deliverables/ply/<scene>.ply. Ends with VERIFY eval.<scene>.
set -uo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/common.sh" "$1"; shift
need_env || exit 1
SANITY=(python "$REPO_DIR/scripts/train/sanity.py" --scene "$SCENE" --model "$OUT")

if [ -f "$OUT_DRIVE/results.json" ] && [ -f "$OUT_DRIVE/split.json" ] && [ -f "$ASKROOM_DRIVE/deliverables/ply/$SCENE.ply" ]; then
  echo "eval.$SCENE already done on Drive: re-emitting its VERIFY"
  fetch_outputs --no-ckpt
  "${SANITY[@]}"; exit $?
fi

fetch_data || exit 1
fetch_outputs --no-ckpt || exit 1
[ -f "$(final_ply)" ] || { echo "no trained model at $(final_ply): run train first"; exit 1; }

cd "$GS_DIR"
for it in $(echo "$FIRST_TEST_ITER $ITERS" | tr ' ' '\n' | sort -nu); do
  n_test_done="$(ls "$OUT/test/ours_$it/renders" 2>/dev/null | wc -l)"
  echo "=== render.py --iteration $it (existing renders: $n_test_done) ==="
  python render.py -m "$OUT" -s "$WORK" --skip_train --iteration "$it" || { echo "render.py failed at $it"; exit 1; }
done
echo "=== metrics.py ==="
python metrics.py -m "$OUT" || { echo "metrics.py failed (LPIPS weights need internet: rerun)"; exit 1; }
cd "$REPO_DIR"

echo "=== split ==="
python "$REPO_DIR/scripts/train/dump_split.py" --repo "$GS_DIR" --data "$WORK" --images "$IMAGES" --model "$OUT"
mkdir -p "$ASKROOM_DRIVE/deliverables/ply"
cp "$(final_ply)" "$ASKROOM_DRIVE/deliverables/ply/$SCENE.ply"
push_outputs
"${SANITY[@]}"
S=$?
cp "$OUT/sanity.json" "$OUT_DRIVE/" 2>/dev/null
exit $S
