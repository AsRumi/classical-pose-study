#!/usr/bin/env bash
# INRIA 3D Gaussian Splatting environment on a Colab T4 — idempotent.
#   1. probe GPU / Python / torch / CUDA / nvcc / gcc / RAM / disk; WHEEL_KEY = py<ver>-torch<ver>-cu<ver>-sm75
#   2. torch CUDA major != nvcc major -> reinstall the same torch/torchvision built for nvcc's CUDA
#   3. clone graphdeco-inria/gaussian-splatting (recursive); pinned to env/versions.lock if present
#   4. CUDA-extension wheels: cached on Drive under wheels/<WHEEL_KEY>/, else built and cached
#   5. python deps: env/requirements-colab-3dgs.lock if present, else install + freeze
#   6. smoke test (random-Gaussian render + backward) and `train.py --help`
# Writes env/versions.lock and env/requirements-colab-3dgs.lock to $ASKROOM_DRIVE/env/ (copy into the repo).
# Env knobs: MAX_JOBS (default 2), SKIP_FUSED_SSIM=1 (train.py imports fused_ssim optionally).
# Ends with a VERIFY env.setup block.
set -uo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export ASKROOM_DRIVE="${ASKROOM_DRIVE:-/content/drive/MyDrive/askroom}"
export ASKROOM_STATUS_DIR="${ASKROOM_STATUS_DIR:-$ASKROOM_DRIVE/status}"
GS_DIR=/content/gaussian-splatting
GS_URL=https://github.com/graphdeco-inria/gaussian-splatting
DRIVE_ENV="$ASKROOM_DRIVE/env"
REPO_LOCK="$REPO_DIR/env/versions.lock"
REPO_REQ="$REPO_DIR/env/requirements-colab-3dgs.lock"
WORK=/content/_setup3dgs
mkdir -p "$WORK" "$DRIVE_ENV" "$ASKROOM_DRIVE/logs"
rm -f "$WORK/smoke.json"
VERIFY_KV=()
STATUS=PASS
NOTES=()

kv()   { VERIFY_KV+=("$1=$2"); }
note() { NOTES+=("$1"); echo "NOTE: $1"; }
finish() {
  [ ${#NOTES[@]} -gt 0 ] && kv notes "$(IFS='; '; echo "${NOTES[*]}")"
  local extra=()
  [ -f "$WORK/smoke.json" ] && extra=(--json-file "$WORK/smoke.json")
  python "$REPO_DIR/scripts/common/verify.py" emit --step env.setup --status "$1" "${extra[@]}" --kv "${VERIFY_KV[@]}"
  exit $([ "$1" = FAIL ] && echo 1 || echo 0)
}
fail() { note "$1"; finish FAIL; }
lockval() { [ -f "$REPO_LOCK" ] && grep -E "^$1=" "$REPO_LOCK" | head -1 | cut -d= -f2- ; }

echo "=== [1/6] probe ==="
GPU="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)"
[ -n "$GPU" ] || fail "no GPU visible: set Runtime -> Change runtime type -> T4 GPU"
kv gpu "$GPU"
echo "$GPU" | grep -q "T4" || fail "GPU is '$GPU', expected Tesla T4"
PYV="$(python -c 'import sys;print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
TORCH_V="$(python -c 'import torch;print(torch.__version__)')"
TORCH_CU="$(python -c 'import torch;print(torch.version.cuda)')"
NVCC_BIN="$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)"
NVCC_V="$("$NVCC_BIN" --version 2>/dev/null | sed -n 's/.*release \([0-9.]*\).*/\1/p')"
GCC_V="$(gcc -dumpfullversion 2>/dev/null || gcc -dumpversion)"
RAM_FREE="$(free -g | awk '/Mem:/{print $7}')"
DISK_FREE="$(df -BG /content | awk 'NR==2{gsub("G","",$4);print $4}')"
DRIVE_FREE="$(df -BG /content/drive 2>/dev/null | awk 'NR==2{gsub("G","",$4);print $4}')"
kv colab_release "${COLAB_RELEASE_TAG:-unknown}"
kv python "$PYV"; kv torch "$TORCH_V"; kv torch_cuda "$TORCH_CU"; kv nvcc "$NVCC_V"; kv gcc "$GCC_V"
kv ram_free_gb "$RAM_FREE"; kv disk_free_gb "$DISK_FREE"; kv drive_free_gb "${DRIVE_FREE:-unknown}"
[ -n "$NVCC_V" ] || fail "nvcc not found"
# Pinned runtime 2026.07 = Python 3.12 / PyTorch 2.11 (fallback 2026.01 = Python 3.12 / PyTorch 2.9).
if [ "$PYV" != "3.12" ] && [ "${ALLOW_ANY_RUNTIME:-0}" != "1" ]; then
  fail "wrong Colab runtime (Python $PYV, torch $TORCH_V): Runtime -> Change runtime type -> Runtime version 2026.07, then Runtime -> Disconnect and delete runtime, and rerun cells A and C"
fi
export PATH="$(dirname "$NVCC_BIN"):$PATH"

echo "=== [2/6] torch CUDA vs nvcc ==="
if [ "${TORCH_CU%%.*}" != "${NVCC_V%%.*}" ]; then
  TV="${TORCH_V%%+*}"
  CU_TAG="cu$(echo "$NVCC_V" | awk -F. '{print $1$2}')"
  TVV="$(python -c 'import torchvision;print(torchvision.__version__.split("+")[0])' 2>/dev/null)"
  note "torch CUDA $TORCH_CU != nvcc $NVCC_V: reinstalling torch==$TV torchvision==$TVV from $CU_TAG"
  pip install -q "torch==$TV" ${TVV:+"torchvision==$TVV"} --index-url "https://download.pytorch.org/whl/$CU_TAG" \
    || fail "torch reinstall for $CU_TAG failed"
  TORCH_V="$(python -c 'import torch;print(torch.__version__)')"
  TORCH_CU="$(python -c 'import torch;print(torch.version.cuda)')"
  kv torch_reinstalled "$TORCH_V (cuda $TORCH_CU)"
fi
WHEEL_KEY="py${PYV/./}-torch${TORCH_V%%+*}-cu${TORCH_CU/./}-sm75"
kv wheel_key "$WHEEL_KEY"

echo "=== [3/6] INRIA repo ==="
PIN_COMMIT="$(lockval inria_commit)"
if [ ! -d "$GS_DIR/.git" ]; then
  git clone --quiet "$GS_URL" "$GS_DIR" || fail "git clone failed"
fi
cd "$GS_DIR"
if [ -n "$PIN_COMMIT" ]; then
  git checkout --quiet "$PIN_COMMIT" || fail "cannot check out pinned commit $PIN_COMMIT"
  LOCK_SRC=repo
else
  LOCK_SRC=first-run
fi
for i in 1 2 3; do git submodule update --quiet --init --recursive && break; sleep 5; done
git submodule status | grep -q '^-' && fail "submodules not initialised"
GS_COMMIT="$(git rev-parse HEAD)"
SUBMODS="$(git submodule status | awk '{print $2"@"substr($1,1,12)}' | sed 's/^[+ ]//' | tr '\n' ' ')"
kv inria_commit "$GS_COMMIT"; kv lock_source "$LOCK_SRC"; kv submodules "$SUBMODS"
# Apply our recorded patches (patches/inria/*.diff), if any, to the pristine clone.
shopt -s nullglob
for p in "$REPO_DIR"/patches/inria/*.diff; do
  if git apply --reverse --check "$p" 2>/dev/null; then echo "patch already applied: $(basename "$p")"
  else git apply "$p" || fail "patch $(basename "$p") does not apply"; note "applied $(basename "$p")"; fi
done

echo "=== [4/6] CUDA extensions ==="
WHEELS="$ASKROOM_DRIVE/wheels/$WHEEL_KEY"
mkdir -p "$WHEELS"
EXTS=(diff-gaussian-rasterization simple-knn fused-ssim)
[ "${SKIP_FUSED_SSIM:-0}" = "1" ] && { EXTS=(diff-gaussian-rasterization simple-knn); note "fused-ssim skipped (train.py imports it optionally)"; }
have_wheel() { compgen -G "$WHEELS/$(echo "$1" | tr - _)-*.whl" >/dev/null; }
WHEEL_MODE=cached
export TORCH_CUDA_ARCH_LIST="7.5" MAX_JOBS="${MAX_JOBS:-2}"
kv max_jobs "$MAX_JOBS"
for ext in "${EXTS[@]}"; do
  if have_wheel "$ext"; then
    echo "cached wheel for $ext"
  else
    WHEEL_MODE=built
    echo "building $ext (TORCH_CUDA_ARCH_LIST=7.5 MAX_JOBS=$MAX_JOBS) ..."
    T0=$(date +%s)
    if ! pip wheel --no-build-isolation --no-deps -w "$WORK/wheels" "submodules/$ext" > "$WORK/build_$ext.log" 2>&1; then
      tail -n 40 "$WORK/build_$ext.log"
      cp "$WORK/build_$ext.log" "$ASKROOM_DRIVE/logs/" 2>/dev/null
      kv build_failed "$ext"
      fail "build of $ext failed (full log: logs/build_$ext.log on Drive)"
    fi
    cp "$WORK"/wheels/$(echo "$ext" | tr - _)-*.whl "$WHEELS/"
    kv "build_s_$ext" "$(( $(date +%s) - T0 ))"
  fi
done
WHL_FILES=()
for ext in "${EXTS[@]}"; do
  f="$(compgen -G "$WHEELS/$(echo "$ext" | tr - _)-*.whl" | head -1)"
  [ -n "$f" ] || fail "no wheel for $ext in $WHEELS"
  WHL_FILES+=("$f")
done
pip install -q --no-deps --force-reinstall "${WHL_FILES[@]}" || fail "pip install of wheels failed"
kv wheels "$WHEEL_MODE"
python -c "import diff_gaussian_rasterization, simple_knn._C" || fail "extension import failed"
if [ "${SKIP_FUSED_SSIM:-0}" != "1" ]; then python -c "import fused_ssim" || fail "fused_ssim import failed"; fi

echo "=== [5/6] python deps ==="
if [ -f "$REPO_REQ" ]; then
  pip install -q -r "$REPO_REQ" || fail "pip install -r requirements-colab-3dgs.lock failed"
  kv pip_deps "from lock"
else
  pip install -q plyfile opencv-python-headless joblib tqdm "imageio[ffmpeg]" || fail "pip install deps failed"
  pip freeze | grep -iE '^(plyfile|opencv-python-headless|joblib|tqdm|imageio|imageio-ffmpeg)==' > "$DRIVE_ENV/requirements-colab-3dgs.lock"
  kv pip_deps "installed + frozen to Drive env/requirements-colab-3dgs.lock"
fi

echo "=== [6/6] smoke test ==="
python "$REPO_DIR/scripts/colab/smoke_rasterizer.py" --repo "$GS_DIR" --out "$WORK/smoke.json" || { note "smoke test failed"; STATUS=FAIL; }
if (cd "$GS_DIR" && python train.py --help > "$WORK/train_help.txt" 2>&1); then kv train_help ok
else tail -n 20 "$WORK/train_help.txt"; kv train_help fail; note "train.py --help failed"; STATUS=FAIL; fi
python -c "import fused_ssim" 2>/dev/null && kv fused_ssim importable || kv fused_ssim absent

# versions.lock (first PASS writes it to Drive; commit a copy under env/ so later sessions pin to it)
if [ "$STATUS" = PASS ]; then
  {
    echo "# INRIA 3DGS environment lock — written by scripts/colab/setup_3dgs.sh $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "colab_runtime_version=2026.07"
    echo "colab_release_tag=${COLAB_RELEASE_TAG:-unknown}"
    echo "gpu=$GPU"; echo "python=$PYV"; echo "torch=$TORCH_V"; echo "torch_cuda=$TORCH_CU"
    echo "nvcc=$NVCC_V"; echo "gcc=$GCC_V"; echo "wheel_key=$WHEEL_KEY"
    echo "inria_repo=$GS_URL"; echo "inria_commit=$GS_COMMIT"
    git -C "$GS_DIR" submodule status --recursive | sed 's/^[+ -]//' | awk '{print "submodule="$2"@"$1}'
  } > "$DRIVE_ENV/versions.lock"
  kv versions_lock "Drive env/versions.lock"
  if [ -f "$REPO_LOCK" ] && [ "$(lockval wheel_key)" != "$WHEEL_KEY" ]; then
    note "wheel key differs from committed lock ($(lockval wheel_key)): check the runtime version is 2026.07"
    STATUS=WARN
  fi
fi
finish "$STATUS"
