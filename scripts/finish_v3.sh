#!/usr/bin/env bash
# After the v3 recording: check every part, re-record broken ones, merge, train a tiny ACT on the result here,
# publish it, check the Hub copy is byte-identical, and only then upload TRAINING_READY.json - the signal that
# wait_train.sh on LABP2D (05_training/labp2d/submit_act.sh wait ...) waits for: it then trains ACT for 100k steps
# and pushes every 20k checkpoint. Nothing here needs SSH to the cluster, so this PC can be on any network.
# Unattended and restartable: each finished step leaves a marker in logs/finish_v3/, so a rerun continues where it
# stopped. run_forever.sh restarts it until logs/finish_v3/report.md exists; cron (keep_recording.sh) restarts that.
#
#   scripts/finish_v3.sh          (exit 0 when everything is done; non-zero = "not yet, run me again later")
set -u
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO" || exit 1
OUT="$REPO/datasets/parts_v3"
MERGED="$REPO/datasets/sim_scripted_v3"
HUB=mobilab-udesc/g1_box_into_box_sim_scripted_v3
MODEL=mobilab-udesc/act-g1-box-into-box-sim-v3
RUN=act-g1-box-into-box-sim-v3
WANT=200          # episodes
MAX_REDO=5        # recordings of one part before it is left out
M="$REPO/logs/finish_v3"
mkdir -p "$M"
exec 9>"$M/.lock"
flock -n 9 || { echo "[finish] $(date '+%F %T') another finish_v3 is running"; exit 9; }
log() { echo "[finish] $(date '+%F %T') $*"; }
lab() { ( source "$REPO/scripts/env.sh" g1lab >/dev/null 2>&1; export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4; "$@" ); }
low() { nice -n 19 ionice -c2 -n7 "$@"; }
episodes() { python3 -c "import json; i=json.load(open('$MERGED/meta/info.json')); print(i['total_episodes'], 'episodes,', i['total_frames'], 'frames')"; }

# 1. the recording
[ -f "$OUT/ALL_DONE" ] || { log "recording not finished yet ($(ls "$OUT"/part_*/DONE 2>/dev/null | wc -l) parts done)"; exit 3; }

# 2. every part checked; broken ones deleted so the recorder records them again
if [ ! -f "$M/validated" ]; then
  log "checking every part (frames decode, episode counts, joints, blank images)"
  rm -f "$OUT/validation.json"
  ( cd 04_recording && lab low timeout 10800 python -m g1lab.validate_parts "$OUT" ) > "$M/validation.log" 2>&1
  checked=$(python3 -c "import json; v=json.load(open('$OUT/validation.json')); print(len(v['good']) + len(v['bad']))" 2>/dev/null)
  nparts=$(python3 -c "import json; print(len(json.load(open('$OUT/schedule.json'))['parts']))")
  [ "$checked" = "$nparts" ] || { log "validate_parts did not check every part (${checked:-0}/$nparts, logs/finish_v3/validation.log)"; exit 4; }
  bad=$(python3 -c "import json; print(' '.join(sorted(json.load(open('$OUT/validation.json'))['bad'])))")
  if [ -n "$bad" ]; then
    redo=""
    for p in $bad; do
      grep -qx "$p" "$M/given_up" 2>/dev/null && continue
      n=$(cat "$M/redo_$p" 2>/dev/null || echo 0)
      if [ "$n" -lt "$MAX_REDO" ]; then
        echo $((n + 1)) > "$M/redo_$p"; rm -rf "${OUT:?}/$p"; redo="$redo $p"
      else
        echo "$p" >> "$M/given_up"; log "$p still bad after $MAX_REDO recordings - leaving it out"
      fi
    done
    if [ -n "$redo" ]; then
      rm -f "$OUT/ALL_DONE" "$OUT/validation.json"
      log "bad parts deleted, the recorder will record them again:$redo"
      "$REPO/scripts/keep_recording.sh" >/dev/null 2>&1
      exit 4
    fi
  fi
  touch "$M/validated"; log "all parts checked: $(grep -c ': ok' "$M/validation.log") ok"
fi

# 3. one dataset, checked frame by frame
if [ ! -f "$M/merged" ]; then
  parts=()   # the paths hold spaces ("G1 simulation"): an array, never word splitting
  for d in "$OUT"/part_*/; do
    d=${d%/}; grep -qx "$(basename "$d")" "$M/given_up" 2>/dev/null || parts+=("$d")
  done
  rm -rf "$MERGED"
  lab low python 05_training/merge_datasets.py --out "$MERGED" --repo-id "$HUB" "${parts[@]}" > "$M/merge.log" 2>&1 \
    || { log "merge failed (logs/finish_v3/merge.log)"; exit 5; }
  ( cd 04_recording && lab low python -m g1lab.check_dataset "$MERGED" ) > "$M/check_merged.log" 2>&1
  grep -q "every video frame decodes .*: yes" "$M/check_merged.log" || { log "merged dataset fails its check"; exit 5; }
  n=$(python3 -c "import json; print(json.load(open('$MERGED/meta/info.json'))['total_episodes'])")
  if [ "$n" != "$WANT" ] && [ ! -s "$M/given_up" ]; then log "merged dataset has $n episodes, not $WANT"; exit 5; fi
  touch "$M/merged"; log "merged: $(episodes)"
fi

# 4. a tiny ACT training on it, here (CPU, a few steps): loads, batches and trains
if [ ! -f "$M/trains_locally" ]; then
  SP="$M/tinytrain"; rm -rf "$SP"
  lab low lerobot-train --dataset.repo_id=$HUB --dataset.root="$MERGED" --policy.type=act --policy.device=cpu \
    --policy.push_to_hub=false --output_dir="$SP/out" --job_name=tinytrain --steps=5 --batch_size=4 --num_workers=2 \
    --save_freq=5 --log_freq=1 --wandb.enable=false > "$M/tinytrain.log" 2>&1 \
    || { log "tiny ACT training failed (logs/finish_v3/tinytrain.log)"; exit 7; }
  [ -f "$SP/out/checkpoints/000005/pretrained_model/model.safetensors" ] || { log "tiny ACT training saved no model"; exit 7; }
  rm -rf "$SP"; touch "$M/trains_locally"; log "a tiny ACT trains on it"
fi

# 5. on the Hub, at the dataset repo's root, tagged v3.0 (what lerobot-train --dataset.repo_id needs);
#    stale files from an earlier publish are deleted, parts/ (the per-part uploads) is kept
if [ ! -f "$M/published" ]; then
  lab bash -c "hf repo create $HUB --repo-type dataset --private --exist-ok >/dev/null 2>&1; \
     timeout 14400 hf upload $HUB '$MERGED' . --repo-type dataset --delete 'meta/*' 'data/*' 'videos/*' \
       --commit-message 'sim_scripted_v3: merged dataset' > '$M/upload.log' 2>&1" \
    || { log "upload of the merged dataset failed: $(grep -v -E 'it/s|Uploading|Processing|New Data|^\s*$' "$M/upload.log" | tail -1 | cut -c1-200) - will retry"; exit 6; }
  lab python - <<EOF || { log "tagging failed - will retry"; exit 6; }
from huggingface_hub import HfApi
api = HfApi()
try:
    api.delete_tag("$HUB", tag="v3.0", repo_type="dataset")
except Exception:
    pass
api.create_tag("$HUB", tag="v3.0", repo_type="dataset")
EOF
  touch "$M/published"; log "published to $HUB (tag v3.0)"
fi

# 6. the Hub copy is byte-identical to the checked one
if [ ! -f "$M/hub_checked" ]; then
  lab low python scripts/hub_matches_local.py "$MERGED" "$HUB" > "$M/hub_check.log" 2>&1
  rc=$?
  if [ $rc != 0 ]; then
    if grep -q "problems$" "$M/hub_check.log"; then
      log "the Hub copy differs from the local one - uploading again"; rm -f "$M/published"
    else log "could not compare with the Hub (network?) - will retry"; fi
    exit 6
  fi
  touch "$M/hub_checked"; log "the Hub copy is identical: $(tail -1 "$M/hub_check.log")"
fi

# 7. the go signal for wait_train.sh on LABP2D
if [ ! -f "$M/ready_marked" ]; then
  python3 - > "$M/TRAINING_READY.json" <<EOF
import json
i = json.load(open("$MERGED/meta/info.json"))
print(json.dumps({"total_episodes": i["total_episodes"], "total_frames": i["total_frames"], "fps": i["fps"],
                  "left_out_parts": open("$M/given_up").read().split() if __import__("os").path.exists("$M/given_up") else [],
                  "checked": "validate_parts, check_dataset (every frame), tiny ACT training, Hub byte-identical",
                  "date": "$(date '+%F %T %z')"}, indent=1))
EOF
  lab bash -c "timeout 600 hf upload $HUB '$M/TRAINING_READY.json' TRAINING_READY.json --repo-type dataset \
     --commit-message 'ready for training' >/dev/null 2>&1" || { log "could not upload TRAINING_READY.json - will retry"; exit 8; }
  touch "$M/ready_marked"; log "TRAINING_READY.json is on the Hub - LABP2D starts training"
fi

# 8. public (asked for: the dataset is public once it is complete and checked)
if [ ! -f "$M/made_public" ]; then
  lab python -c "from huggingface_hub import HfApi; HfApi().update_repo_settings('$HUB', private=False, repo_type='dataset')" \
    > "$M/public.log" 2>&1 || { log "could not make $HUB public - will retry"; exit 8; }
  touch "$M/made_public"; log "$HUB is public"
fi

# 9. report
{
  echo "# v3 dataset and ACT training - $(date '+%F %T')"
  echo
  echo "- dataset: https://huggingface.co/datasets/$HUB (public, tag v3.0) - $(episodes)"
  echo "- checks: every part (validate_parts), every video frame of the merged dataset, a tiny ACT training here, Hub copy byte-identical"
  echo "- parts re-recorded: $(ls "$M"/redo_* 2>/dev/null | sed 's:.*/redo_::' | tr '\n' ' ')"
  echo "- parts left out: $(cat "$M/given_up" 2>/dev/null | tr '\n' ' ')"
  echo "- training: LABP2D wait_train.sh ($RUN) starts on TRAINING_READY.json; checkpoints every 20k steps pushed to"
  echo "  https://huggingface.co/$MODEL - private while training, made public by the cluster after the last checkpoint;"
  echo "  checkpoints/<step>/pretrained_model, newest at the root"
  echo "- status (needs SSH): 05_training/labp2d/submit_act.sh status $RUN"
} > "$M/report.md"
log "all done - logs/finish_v3/report.md"
exit 0
