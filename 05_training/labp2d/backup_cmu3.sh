#!/usr/bin/env bash
# ACT on the v3 dataset on cmu3 (RTX A5500, 24 GB), pushed to MODEL as it goes - the "backup" run of 2026-11-22.
# cmu3 does not mount /mnt/scratch, so it runs 05_training/colab/train_act_hub.py, which needs no shared folder:
# it trains on cmu3's local disk and pushes every checkpoint straight to the Hub (the newest with its optimizer
# state, so a restart resumes from it).
#
# Runs on the login node (nohup). Reserves cmu3 with SLURM (LABP2D: at most 1 day per job), starts the container
# on it over SSH, logs progress, releases the reservation when training is done. If the reservation ends first, the
# container is stopped, cmu3 is reserved again and the container restarted - it resumes from the newest
# checkpoint. A failed training is retried up to 3 times.
#
# Uploads use LFS (HF_HUB_DISABLE_XET=1): from LABP2D, Xet requests hang for hours (2026-11-21/22).
# Needs on cmu3: ~/g1_act_backup/train_act_hub.py, ~/g1_act_backup/hf.env (HF_TOKEN=..., mode 600), the image.
#   nohup setsid bash backup_cmu3.sh > /dev/null 2>&1 < /dev/null &
#   log: /mnt/scratch/$USER/outputs/act-v3-backup.ctl.log
set -u
RUN=act-v3-backup NODE=cmu3
IMG=huggingface/lerobot-gpu@sha256:8ec5cb98034a2e2da907d9ff89bff81064d2b7a2249e0e4ff8bbb26c72ffa203
DATASET=mobilab-udesc/g1_box_into_box_sim_scripted_v3
MODEL=mobilab-udesc/act-g1-box-into-box-sim-v3-backup
STEPS=100000 SAVE=20000 BATCH=16 WORKERS=12 CPUS=16 MEM=64G HOURS=24
OUT=/mnt/scratch/$USER/outputs
mkdir -p "$OUT"
exec >> "$OUT/$RUN.ctl.log" 2>&1
log() { echo "[backup] $(date '+%F %T') $*"; }
on() { ssh -o BatchMode=yes -o StrictHostKeyChecking=no -o ServerAliveInterval=30 "$NODE" "$1"; }

reserve() {   # -> job id of a running reservation named RUN on NODE (taking one, waiting if needed)
  local j
  while true; do
    j=$(squeue -u "$USER" -h -n "$RUN" -t RUNNING -o %i | head -1)
    [ -n "$j" ] && { echo "$j"; return; }
    for p in $(squeue -u "$USER" -h -n "$RUN" -t PENDING -o %i); do scancel "$p"; done
    j=$(salloc --no-shell -J "$RUN" -w "$NODE" --cpus-per-task=$CPUS --mem=$MEM --time=$HOURS:00:00 --immediate=60 2>&1 \
        | grep -oP "Granted job allocation \K[0-9]+")
    [ -n "$j" ] && { log "reserved $NODE for $HOURS h (job $j)" >&2; echo "$j"; return; }
    log "$NODE cannot be reserved now - retrying in 10 min" >&2; sleep 600
  done
}
alive() { squeue -h -j "$1" -t RUNNING 2>/dev/null | grep -q . || { sleep 30; squeue -h -j "$1" -t RUNNING 2>/dev/null | grep -q .; }; }
keep_logs() { { echo "===== $(date '+%F %T')"; on "docker logs $RUN 2>&1 | tr '\r' '\n' | grep -v -E '^\s*$|^Training:' "; } >> "$OUT/$RUN.train.log" 2>&1; }

log "start: $DATASET -> $MODEL, $STEPS steps, checkpoint every $SAVE, batch $BATCH, image $IMG"
fails=0
while true; do
  J=$(reserve)
  on "docker rm -f $RUN >/dev/null 2>&1; docker run -d --name $RUN --gpus all --shm-size 16g --user \$(id -u):\$(id -g) \
      --env-file \$HOME/g1_act_backup/hf.env -e HOME=/work -e HF_HOME=/work/hf -e HF_LEROBOT_HOME=/work/hf/lerobot \
      -e TORCH_HOME=/work/torch -e TRITON_CACHE_DIR=/work/triton -e HF_HUB_DISABLE_PROGRESS_BARS=1 \
      -e HF_HUB_DISABLE_XET=1 \
      -v \$HOME/g1_act_backup:/work -w /work $IMG python /work/train_act_hub.py --dataset $DATASET --model $MODEL \
      --out /work/outputs --job-name $RUN --steps $STEPS --save-freq $SAVE --batch $BATCH --workers $WORKERS --public" >/dev/null \
    || { log "could not start the container - retrying in 5 min"; sleep 300; continue; }
  log "container started on $NODE (reservation $J)"
  seen=""
  while true; do
    sleep 60
    state=$(on "docker inspect -f '{{.State.Running}} {{.State.ExitCode}}' $RUN 2>/dev/null || echo gone" || echo unknown)
    new=$(on "docker logs --tail 400 $RUN 2>&1 | tr '\r' '\n' | grep -E '^\[train_act_hub\]|Traceback|Error' | tail -5" 2>/dev/null)
    while IFS= read -r l; do
      [ -n "$l" ] && ! grep -qxF -- "$l" <<< "$seen" && { echo "  $l"; seen="$seen"$'\n'"$l"; }
    done <<< "$new"
    p=$(on "docker logs --tail 50 $RUN 2>&1 | tr '\r' '\n' | grep -oE '[0-9]+/$STEPS \[[^]]*\]' | tail -1" 2>/dev/null)
    [ -n "$p" ] && [ $(( 10#$(date +%M) % 15 )) = 0 ] && log "progress $p"
    case "$state" in
      true*) ;;
      unknown) log "cannot reach $NODE - retrying" ;;
      *)
        keep_logs; on "docker rm $RUN >/dev/null 2>&1"
        if [ "${state#* }" = 0 ]; then
          log "training finished, every checkpoint is on $MODEL - releasing reservation $J"; scancel "$J"; exit 0
        fi
        fails=$((fails + 1))
        log "training ended with exit code ${state#* } (failure $fails) - end of its log:"; tail -4 "$OUT/$RUN.train.log"
        [ "$fails" -le 3 ] || { log "giving up after $fails failures - releasing reservation $J"; scancel "$J"; exit 1; }
        sleep 120; continue 2 ;;
    esac
    if ! alive "$J"; then
      log "reservation $J has ended - stopping the container, it will resume from the newest checkpoint"
      keep_logs; on "docker stop $RUN >/dev/null 2>&1; docker rm $RUN >/dev/null 2>&1"
      continue 2
    fi
  done
done
