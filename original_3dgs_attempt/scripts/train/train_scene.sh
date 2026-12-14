#!/usr/bin/env bash
# Train one scene with the official INRIA train.py on the Colab T4. Resumable and idempotent.
#   bash scripts/train/train_scene.sh <scene> [extra train.py args, e.g. --data_device cpu]
# - copies the scene from Drive to local disk; trains into /content/outputs/<scene>
# - mirrors the model dir to Drive every 5 min; keeps only the newest two chkpnt*.pth
# - resumes from the newest checkpoint on Drive (falls back to the older one if it will not load)
# - logs VRAM every 15 s (vram.log) and an ETA probe at ~1000 iterations
# Ends with VERIFY train.<scene>.
set -uo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/common.sh" "$1"; shift
EXTRA=("$@")
need_env || exit 1

SUMMARY=(python "$REPO_DIR/scripts/train/train_summary.py" --scene "$SCENE" --model "$OUT" --iterations "$ITERS")

# --- already done? (final ply + summary on Drive) ---
if [ -f "$OUT_DRIVE/point_cloud/iteration_$ITERS/point_cloud.ply" ] && [ -f "$OUT_DRIVE/train_summary.json" ]; then
  echo "train.$SCENE already complete on Drive: re-emitting its VERIFY"
  fetch_outputs --no-ckpt
  "${SUMMARY[@]}"; exit $?
fi

fetch_data || exit 1
fetch_outputs || exit 1

prune_ckpts() {  # keep the newest two checkpoints in $1
  ls "$1"/chkpnt*.pth 2>/dev/null | sed -E 's/.*chkpnt([0-9]+)\.pth/\1 &/' | sort -n | head -n -2 | cut -d' ' -f2- | xargs -r rm -f
}

# --- resume ---
RESUME=()
RESUMED_FROM=none
for ck in $(ls "$OUT"/chkpnt*.pth 2>/dev/null | sed -E 's/.*chkpnt([0-9]+)\.pth/\1/' | sort -rn); do
  f="$OUT/chkpnt$ck.pth"
  if python -c "import sys,torch; m,it=torch.load(sys.argv[1], map_location='cpu'); assert it==int(sys.argv[2])" "$f" "$ck" 2>"$OUT/ckpt_load_err.txt"; then
    RESUME=(--start_checkpoint "$f"); RESUMED_FROM=$ck; break
  else
    echo "checkpoint $f does not load:"; tail -n 3 "$OUT/ckpt_load_err.txt"
    if grep -q "weights_only" "$OUT/ckpt_load_err.txt"; then
      python "$REPO_DIR/scripts/common/verify.py" emit --step "train.$SCENE" --status FAIL \
        --kv "error=torch.load weights_only refused checkpoint $ck (PyTorch>=2.6 default)" \
             "fix=train.py torch.load(checkpoint, weights_only=False) as a recorded patch"
      exit 1
    fi
  fi
done
echo "resume: $RESUMED_FROM"
echo "$RESUMED_FROM" > "$OUT/resumed_from.txt"

# --- background helpers ---
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -l 15 >> "$OUT/vram.log" 2>/dev/null &
VRAM_PID=$!
(
  probed=0
  while sleep 300; do
    prune_ckpts "$OUT"; push_outputs; prune_ckpts "$OUT_DRIVE"
    echo "[sync $(date -u +%H:%M:%SZ)] model dir mirrored to Drive"
  done
) &
SYNC_PID=$!
(
  while sleep 20; do
    line="$(tr '\r' '\n' < "$OUT/train.log" 2>/dev/null | grep -oE '[0-9]+/[0-9]+ \[[0-9:]+<[0-9:]+' | tail -1)"
    it="${line%%/*}"
    if [ -n "$it" ] && [ "$it" -ge $(( ${RESUMED_FROM/none/0} + 1000 )) ]; then
      eta="${line##*<}"
      echo "[ETA probe] iteration $it: remaining $eta (h:mm:ss or mm:ss)" | tee "$OUT/eta_probe.txt"
      break
    fi
  done
) &
ETA_PID=$!
cleanup() { kill "$VRAM_PID" "$SYNC_PID" "$ETA_PID" 2>/dev/null; }
trap cleanup EXIT

# --- train ---
T0=$(date +%s)
cd "$GS_DIR"
echo "=== train.py $SCENE: $ITERS iterations, images=$IMAGES, resume=$RESUMED_FROM, extra=${EXTRA[*]:-none} ===" | tee -a "$OUT/train.log"
# shellcheck disable=SC2086
python train.py -s "$WORK" -i "$IMAGES" -m "$OUT" --eval --iterations "$ITERS" \
  --test_iterations $TEST_ITERS --save_iterations $SAVE_ITERS --checkpoint_iterations $CKPT_ITERS \
  --disable_viewer "${RESUME[@]}" "${EXTRA[@]}" 2>&1 | tee -a "$OUT/train.log"
RC=${PIPESTATUS[0]}
cd "$REPO_DIR"
echo "$(( $(date +%s) - T0 )) $RESUMED_FROM ${EXTRA[*]:-}" >> "$OUT/train_sessions.txt"
cleanup
prune_ckpts "$OUT"; push_outputs; prune_ckpts "$OUT_DRIVE"
[ $RC -eq 0 ] || echo "train.py exited with code $RC (see the log above: CUDA out of memory? Killed?)"
"${SUMMARY[@]}" --exit-code "$RC"
S=$?
[ -f "$OUT/train_summary.json" ] && cp "$OUT/train_summary.json" "$OUT_DRIVE/"
exit $S
