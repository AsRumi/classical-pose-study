#!/usr/bin/env bash
# Benchmark data -> Drive (run on a Colab CPU runtime; no GPU needed). Idempotent and resumable.
#   Mip-NeRF 360: room + counter (images_2/, sparse/, poses_bounds.npy)  -> askroom/data/{room,counter}/
#   LERF (lerf_ovs, LangSplat release): teatime images + sparse, teatime labels -> askroom/data/{teatime,label/teatime}/
# --from-drive : use zips already uploaded to askroom/raw/ (360_v2.zip, lerf_ovs*.zip) instead of downloading.
# Ends with VERIFY data.benchmarks (scripts/data/check_benchmarks.py).
set -uo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export ASKROOM_DRIVE="${ASKROOM_DRIVE:-/content/drive/MyDrive/askroom}"
DATA="$ASKROOM_DRIVE/data"
RAW="$ASKROOM_DRIVE/raw"
TMP=/content/_bench
M360_URL=http://storage.googleapis.com/gresearch/refraw360/360_v2.zip
LERF_URL="https://drive.google.com/file/d/1QF1Po5p5DwTjFHu6tnTeYs_G0egMVmHt/view?usp=sharing"
FROM_DRIVE=0
[ "${1:-}" = "--from-drive" ] && FROM_DRIVE=1
mkdir -p "$DATA" "$TMP"

have_scene() {  # <scene> <images-dir>: images + sparse/0/images.bin already on Drive
  [ -f "$DATA/$1/sparse/0/images.bin" ] && [ -n "$(ls -A "$DATA/$1/$2" 2>/dev/null)" ]
}
prefix_of() {  # <zip> <sub-path, e.g. room/images_2/>: print the folder prefix inside the zip ("" or ".../")
  unzip -Z1 "$1" | python3 -c '
import sys
sub = sys.argv[1]
for line in sys.stdin:
    i = line.find(sub)
    if i >= 0 and (i == 0 or line[i - 1] == "/"):
        print(line[:i]); break' "$2"
}

extract() {  # <zip> <dest> <path-prefix>...: extract every member under each prefix; fail if one matches nothing
  python3 - "$@" <<'PY'
import sys, zipfile
zp, dest, prefixes = sys.argv[1], sys.argv[2], sys.argv[3:]
with zipfile.ZipFile(zp) as z:
    names = z.namelist()
    for pre in prefixes:
        hit = [n for n in names if n.startswith(pre) and not n.endswith("/")]
        if not hit:
            sys.exit(f"nothing in the zip under {pre!r}")
        for n in hit:
            z.extract(n, dest)
        print(f"extracted {len(hit)} files under {pre}")
PY
}

# ---------------- Mip-NeRF 360 ----------------
if have_scene room images_2 && have_scene counter images_2; then
  echo "room and counter already on Drive: skipping Mip-NeRF 360"
else
  ZIP="$TMP/360_v2.zip"
  if [ "$FROM_DRIVE" = 1 ]; then
    cp -v "$RAW/360_v2.zip" "$ZIP" || { echo "no $RAW/360_v2.zip"; exit 1; }
  else
    echo "downloading 360_v2.zip (~12.5 GB; resumes with -c) ..."
    wget -c -q --show-progress --progress=dot:giga -O "$ZIP" "$M360_URL" || { echo "wget failed: rerun (it resumes)"; exit 1; }
  fi
  unzip -l "$ZIP" | head -n 15
  for S in room counter; do
    if have_scene "$S" images_2; then echo "$S already on Drive"; continue; fi
    P="$(prefix_of "$ZIP" "$S/images_2/")"
    echo "extracting $S (zip prefix: '${P}')"
    rm -rf "$TMP/m360"
    extract "$ZIP" "$TMP/m360" "${P}$S/images_2/" "${P}$S/sparse/" "${P}$S/poses_bounds.npy" \
      || { echo "extracting $S failed"; exit 1; }
    mkdir -p "$DATA/$S"
    rsync -a "$TMP/m360/${P}$S/" "$DATA/$S/" || { echo "rsync of $S to Drive failed"; exit 1; }
  done
  rm -rf "$TMP/m360"
fi

# ---------------- LERF teatime ----------------
if have_scene teatime images && [ -n "$(ls "$DATA/label/teatime/"*.json 2>/dev/null)" ]; then
  echo "teatime + labels already on Drive: skipping LERF"
else
  if [ "$FROM_DRIVE" = 1 ]; then
    LZ="$(ls "$RAW"/lerf_ovs*.zip 2>/dev/null | head -1)"
    [ -n "$LZ" ] || { echo "no $RAW/lerf_ovs*.zip"; exit 1; }
    cp -v "$LZ" "$TMP/lerf_ovs.zip"
  elif [ ! -s "$TMP/lerf_ovs.zip" ]; then
    pip install -q gdown
    gdown --fuzzy "$LERF_URL" -O "$TMP/lerf_ovs.zip" || {
      echo "gdown failed (quota/permission). Download the file in a browser:"
      echo "  $LERF_URL"
      echo "upload it to Drive askroom/raw/ (keep a name starting with lerf_ovs and ending .zip), then:"
      echo "  !bash scripts/colab/run.sh download_benchmarks --from-drive"
      exit 1; }
  fi
  LZ="$TMP/lerf_ovs.zip"
  unzip -Z1 "$LZ" | grep -E "teatime" | head -n 12
  P="$(prefix_of "$LZ" "teatime/images/")"
  LP="$(prefix_of "$LZ" "label/teatime/")"
  echo "teatime zip prefix: '${P}'  label prefix: '${LP}'"
  rm -rf "$TMP/lerf"
  extract "$LZ" "$TMP/lerf" "${P}teatime/images/" "${P}teatime/sparse/" "${LP}label/teatime/" \
    || { echo "extracting teatime failed"; exit 1; }
  mkdir -p "$DATA/teatime" "$DATA/label/teatime"
  rsync -a "$TMP/lerf/${P}teatime/" "$DATA/teatime/" && rsync -a "$TMP/lerf/${LP}label/teatime/" "$DATA/label/teatime/" \
    || { echo "rsync of teatime to Drive failed"; exit 1; }
  rm -rf "$TMP/lerf"
fi

df -h /content/drive | tail -1
python "$REPO_DIR/scripts/data/check_benchmarks.py" --data "$DATA"
