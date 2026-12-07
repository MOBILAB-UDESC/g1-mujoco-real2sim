#!/usr/bin/env bash
# Upload finished recording parts to the Hugging Face Hub, one by one, as they finish - and keep trying through
# Wi-Fi drops. Runs until every part of the recording is done and uploaded. Waits (does not fail) while this PC
# is not logged in to Hugging Face: `source scripts/env.sh g1lab && hf auth login` once, it starts by itself.
#
#   scripts/upload_parts.sh [OUT_DIR] [HUB_REPO]      (default datasets/parts_v3, mobilab-udesc/g1_box_into_box_sim_scripted_v3)
#
# Each part goes to parts/part_NN/ in the dataset repo (created private if missing); part_NN/UPLOADED marks it.
# 05_training/merge_datasets.py joins the parts into one dataset afterwards.
set -u
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="$(realpath -m "${1:-$REPO/datasets/parts_v3}")"
HUB="${2:-mobilab-udesc/g1_box_into_box_sim_scripted_v3}"
source "$REPO/scripts/env.sh" g1lab >/dev/null 2>&1
log() { echo "[upload] $(date '+%F %T') $*"; }
created=0
tries=0
while true; do
  # the merged dataset (scripts/finish_v3.sh) holds every episode: per-part uploads would only compete with it
  [ -f "$REPO/logs/finish_v3/merged" ] && { log "the merged dataset supersedes the per-part uploads - stopping"; exit 0; }
  who=$(timeout 60 hf auth whoami 2>&1)
  if [ $? -ne 0 ] || echo "$who" | grep -qi "not logged in"; then
    log "not logged in to Hugging Face (or no internet) - waiting"; sleep 300; continue
  fi
  if [ "$created" = 0 ]; then
    timeout 120 hf repo create "$HUB" --repo-type dataset --private --exist-ok >/dev/null 2>&1 && created=1 \
      || { log "could not create / reach $HUB - retrying"; sleep 120; continue; }
  fi
  pending=0
  for p in "$OUT"/part_*/; do
    p="${p%/}"
    [ -f "$p/DONE" ] || continue
    [ -f "$p/UPLOADED" ] && continue
    pending=1
    name=$(basename "$p")
    # tries alternate between the Xet and the plain LFS upload: on a weak link Xet resends whole 64 MB chunks
    # after every timeout, LFS may do better (or the other way round)
    tries=$((tries + 1)); xet=$((tries % 2)); t0=$(date +%s)
    log "uploading $name ($([ $xet = 1 ] && echo Xet || echo LFS), $(du -sh "$p" | cut -f1))"
    if HF_HUB_DISABLE_XET=$((1 - xet)) timeout 7200 hf upload "$HUB" "$p" "parts/$name" --repo-type dataset \
         --exclude DONE --exclude UPLOADED --commit-message "$name: scripted v3 episodes" >/dev/null 2>&1; then
      touch "$p/UPLOADED"
      log "uploaded $name in $(( ($(date +%s) - t0) / 60 )) min ($(ls "$OUT"/part_*/UPLOADED 2>/dev/null | wc -l) parts on the Hub)"
    else
      log "upload of $name failed after $(( ($(date +%s) - t0) / 60 )) min (Wi-Fi?) - will retry"; sleep 60
    fi
  done
  if [ -f "$OUT/ALL_DONE" ] && [ "$pending" = 0 ]; then
    for f in schedule.json attempts.jsonl; do
      timeout 600 hf upload "$HUB" "$OUT/$f" "parts/$f" --repo-type dataset >/dev/null 2>&1
    done
    log "all parts uploaded to $HUB"; exit 0
  fi
  sleep 300
done
