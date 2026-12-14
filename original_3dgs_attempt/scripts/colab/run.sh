#!/usr/bin/env bash
# Step dispatcher for Colab. Called from cell C of colab/runner.ipynb:  !bash scripts/colab/run.sh <subcommand> [args]
#
#   setup                               INRIA 3DGS environment (same as cell B)         step id env.setup
#   download_benchmarks [--from-drive]  room/counter/teatime -> Drive                   step id data.benchmarks
#   train <scene>                       3DGS training                                   step id train.<scene>
#   eval <scene>                        render test views + metrics                     step id eval.<scene>
#   video <scene>                       fly-through video                               step id video.<scene>
#   offtraj <scene>                     off-trajectory renders (own rooms)              step id offtraj.<scene>
#   unpack <scene>                      unzip <scene>_posed.zip on Drive, check manifest  step id unpack.<scene>
#   full <scene>                        train -> eval -> video (-> offtraj for own rooms); each sub-step skips itself if done
#
# Every sub-step tees its output to $ASKROOM_DRIVE/logs/<step>_<UTC>.log.
# AUTO_UNASSIGN=1 releases the Colab runtime after the last VERIFY (saves GPU quota).
set -uo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_DIR"
export ASKROOM_DRIVE="${ASKROOM_DRIVE:-/content/drive/MyDrive/askroom}"
export ASKROOM_STATUS_DIR="${ASKROOM_STATUS_DIR:-$ASKROOM_DRIVE/status}"
export PYTHONUNBUFFERED=1
LOG_DIR="$ASKROOM_DRIVE/logs"

usage() { sed -n '2,15p' "$0"; exit 2; }
[ $# -ge 1 ] || usage
CMD="$1"; shift

need_scene() {
  [ $# -ge 1 ] || { echo "run.sh $CMD: missing <scene>"; exit 2; }
  python scripts/common/scene_cfg.py "$1" name >/dev/null || exit 2
}

# run_step <step-id> <command...>: run with a tee'd log; returns the command's exit code
run_step() {
  local step="$1"; shift
  mkdir -p "$LOG_DIR"
  local log="$LOG_DIR/${step}_$(date -u +%Y%m%dT%H%M%SZ).log"
  echo ">>> [$step] $* (log: $log)"
  if [ ! -e "${1}" ] && [[ "$1" == *.sh || "$1" == *.py ]]; then
    echo "run.sh: $1 does not exist yet (later step) — nothing run" | tee -a "$log"
    return 2
  fi
  local rc
  case "$1" in
    *.sh) bash "$@" 2>&1 | tee -a "$log"; rc=${PIPESTATUS[0]} ;;
    *.py) python "$@" 2>&1 | tee -a "$log"; rc=${PIPESTATUS[0]} ;;
    *)    "$@" 2>&1 | tee -a "$log"; rc=${PIPESTATUS[0]} ;;
  esac
  echo "<<< [$step] exit $rc"
  return "$rc"
}

maybe_unassign() {
  if [ "${AUTO_UNASSIGN:-0}" = "1" ]; then
    echo "AUTO_UNASSIGN=1: releasing the runtime in 30 s (logs and status are on Drive)"
    sleep 30
    python -c "from google.colab import runtime; runtime.unassign()" || true
  fi
}

RC=0
case "$CMD" in
  setup)               run_step env.setup scripts/colab/setup_3dgs.sh "$@"; RC=$? ;;
  download_benchmarks) run_step data.benchmarks scripts/data/download_benchmarks.sh "$@"; RC=$? ;;
  train)   need_scene "$@"; run_step "train.$1"   scripts/train/train_scene.sh "$@"; RC=$? ;;
  eval)    need_scene "$@"; run_step "eval.$1"    scripts/train/eval_scene.sh "$@"; RC=$? ;;
  video)   need_scene "$@"; run_step "video.$1"   scripts/train/render_video.py --scene "$@"; RC=$? ;;
  offtraj) need_scene "$@"; run_step "offtraj.$1" scripts/train/render_offtraj.py --scene "$@"; RC=$? ;;
  unpack)  need_scene "$@"; run_step "unpack.$1"  scripts/capture/unpack_scene.py --scene "$@"; RC=$? ;;
  full)
    need_scene "$@"
    S="$1"; shift
    KIND="$(python scripts/common/scene_cfg.py "$S" kind)"
    run_step "train.$S" scripts/train/train_scene.sh "$S" "$@"; RC=$?
    [ $RC -eq 0 ] && { run_step "eval.$S" scripts/train/eval_scene.sh "$S"; RC=$?; }
    [ $RC -eq 0 ] && { run_step "video.$S" scripts/train/render_video.py --scene "$S"; RC=$?; }
    if [ $RC -eq 0 ] && [ "$KIND" = "own" ]; then
      run_step "offtraj.$S" scripts/train/render_offtraj.py --scene "$S"; RC=$?
    fi
    echo "=== full $S finished with exit $RC — see the VERIFY blocks above ==="
    ;;
  -h|--help|help) usage ;;
  *) echo "run.sh: unknown subcommand '$CMD'"; usage ;;
esac

maybe_unassign
exit $RC
