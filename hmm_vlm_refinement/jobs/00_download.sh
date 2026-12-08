#!/bin/bash
# Download + unzip Cholec80 into ~/datasets, verify, delete zip, then run 01_base.
# Resumable: re-running skips finished steps (wget -c continues a partial download).
set -euo pipefail
URL=https://s3.unistra.fr/camma_public/datasets/cholec80/cholec80.zip
SIZE=74916858781
PROJ=$HOME/projects/surgrefine
DS=$HOME/datasets
mkdir -p "$DS" "$PROJ/logs"
cd "$DS"

find_root() { find "$DS" -maxdepth 3 -type d -name phase_annotations -printf '%h\n' | head -1; }
ROOT=$(find_root || true)

if [ -z "$ROOT" ] || [ "$(ls "$ROOT/videos"/*.mp4 2>/dev/null | wc -l)" -ne 80 ]; then
  echo "== download $(date)"
  wget -c --progress=dot:giga "$URL" -O cholec80.zip
  [ "$(stat -c %s cholec80.zip)" -eq "$SIZE" ] || { echo "size mismatch, re-run to resume"; exit 1; }
  echo "== unzip $(date)"
  unzip -n -q cholec80.zip -d "$DS"
  ROOT=$(find_root)
fi

echo "== verify in $ROOT"
nv=$(ls "$ROOT/videos"/*.mp4 | wc -l)
np=$(ls "$ROOT/phase_annotations" | wc -l)
nt=$(ls "$ROOT/tool_annotations" | wc -l)
echo "videos=$nv phase=$np tool=$nt"
[ "$nv" -eq 80 ] && [ "$np" -eq 80 ] && [ "$nt" -eq 80 ] || { echo "COUNT CHECK FAILED, zip kept"; exit 1; }
rm -f "$DS/cholec80.zip"; echo "zip deleted"

if [ "$ROOT" != "$DS/cholec80" ]; then
  sed -i "s|^export CHOLEC80=.*|export CHOLEC80=\${CHOLEC80:-$ROOT}   # folder with videos/ phase_annotations/ tool_annotations/|" "$PROJ/jobs/env.sh"
  echo "CHOLEC80 set to $ROOT in jobs/env.sh"
fi

echo "== 01_base $(date)"
cd "$PROJ" && bash jobs/01_base.slurm 2>&1 | tee logs/01_base.log
echo "== DONE $(date)"
