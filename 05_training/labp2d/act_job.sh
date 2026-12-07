#!/usr/bin/env bash
# Controller of one ACT training run on LABP2D. Runs on the login node cmu0 (nohup, started by submit_act.sh or
# wait_train.sh), where SLURM commands work; the training runs in Docker on the reserved GPU node, driven over SSH
# (the way dsrun / dsbatch work: SLURM reserves, Docker runs in an independent SSH session on the node).
#   - starts the g1-lerobot README's lerobot-train (huggingface/lerobot-gpu image) on the node,
#     or resumes it from the run's last checkpoint if the run folder already has one;
#   - pushes every saved checkpoint to the Hub as soon as it is complete:
#       <MODEL_REPO>/checkpoints/<step>/pretrained_model/   one per --save_freq
#       <MODEL_REPO>/ (root)                                the newest one (download-model.sh's "last")
#   - when training has ended and every checkpoint is up, releases the SLURM reservation.
#
#   act_job.sh JOB_ID NODE RUN_NAME DATASET_REPO MODEL_REPO STEPS SAVE_FREQ BATCH
#
# Exit codes: 0 trained and every checkpoint pushed (reservation released); 1 the reservation ended first (the
# container is stopped and removed, so a new reservation can resume); 2 training failed (reservation released,
# unless KEEP_RESERVATION_ON_FAIL=1 - wait_train.sh keeps it to retry).
# The Hugging Face token is read from /mnt/scratch/$USER/.cache/huggingface/token (mode 600, copied there by
# submit_act.sh): the scratch folder is shared by the login and GPU nodes, and it is HF_HOME in the container.
set -u
JOB=$1 NODE=$2 RUN=$3 DATASET=$4 MODEL=$5 STEPS=$6 SAVE=$7 BATCH=$8
DATA=/mnt/scratch/$USER
OUTD=$DATA/outputs/$RUN
CK=$OUTD/checkpoints
LOG=$DATA/outputs/$RUN.job.log
TLOG=$DATA/outputs/$RUN.train.log
IMAGE=${IMAGE:-huggingface/lerobot-gpu:latest}
mkdir -p "$DATA/outputs"
exec >> "$LOG" 2>&1
log() { echo "[act_job] $(date '+%F %T') $*"; }
on_node() { ssh -o BatchMode=yes -o StrictHostKeyChecking=no -o ServerAliveInterval=30 "$NODE" "$1"; }
[ -s "$DATA/.cache/huggingface/token" ] || { log "no token in $DATA/.cache/huggingface/token"; scancel "$JOB"; exit 2; }
FINAL=$(printf "%06d" "$STEPS")

RUNARGS="--shm-size 16gb --user \$(id -u):\$(id -g) -v $DATA:/data -w /data -e HOME=/data \
 -e HF_HOME=/data/.cache/huggingface -e HF_LEROBOT_HOME=/data/.cache/huggingface/lerobot \
 -e HF_HUB_DISABLE_PROGRESS_BARS=1 -e TORCH_HOME=/data/.cache/torch -e TRITON_CACHE_DIR=/data/.cache/triton"
log "run $RUN on $NODE (reservation $JOB): $STEPS steps, checkpoint every $SAVE, batch $BATCH, $DATASET -> $MODEL"
log "node: $(on_node "hostname; nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader; docker inspect --format '{{index .RepoDigests 0}}' $IMAGE" | tr '\n' ' ')"

keep_logs() { { echo "===== $(date '+%F %T') container $RUN on $NODE"; on_node "docker logs $RUN"; } >> "$TLOG" 2>&1; }

if on_node "docker ps -a --format '{{.Names}}'" | grep -qx "$RUN"; then
  log "container $RUN exists already - watching it"
elif [ -f "$CK/$FINAL/pretrained_model/model.safetensors" ]; then
  log "the final checkpoint $FINAL exists already - only pushing what is left"
elif [ -f "$CK/last/pretrained_model/train_config.json" ]; then
  log "resuming from $(readlink "$CK/last" 2>/dev/null || echo last)"
  on_node "docker run -d --name $RUN --gpus all $RUNARGS $IMAGE lerobot-train --resume=true \
    --config_path=/data/outputs/$RUN/checkpoints/last/pretrained_model/train_config.json" >/dev/null
else
  rm -rf "$OUTD"   # a failed start without checkpoints: lerobot-train refuses an existing output_dir
  on_node "docker run -d --name $RUN --gpus all $RUNARGS $IMAGE lerobot-train \
    --dataset.repo_id=$DATASET --policy.type=act --policy.device=cuda --policy.push_to_hub=false \
    --output_dir=/data/outputs/$RUN --job_name=$RUN --steps=$STEPS --save_freq=$SAVE --batch_size=$BATCH \
    --num_workers=12 --log_freq=100" >/dev/null
  log "training started"
fi

PUSHES=0
push() {   # step folder name -> checkpoints/<step>/pretrained_model and the repo root. At most 30 min per try (a
           # stalled upload is killed). The plain LFS upload first: from LABP2D (~0.5 MB/s up) Xet's 64 MB chunks
           # time out and retry forever, LFS takes ~7 min per checkpoint (tested 2026-11-21); Xet every 3rd try.
  PUSHES=$((PUSHES + 1))
  local xet=0; [ $((PUSHES % 3)) = 0 ] && xet=1
  on_node "docker rm -f push_$RUN >/dev/null 2>&1; timeout 1800 docker run --rm --name push_$RUN -e HF_HUB_DISABLE_XET=$xet $RUNARGS $IMAGE bash -c \"hf repo create $MODEL --repo-type model --private --exist-ok >/dev/null 2>&1; \
    hf upload $MODEL /data/outputs/$RUN/checkpoints/$1/pretrained_model checkpoints/$1/pretrained_model --repo-type model \
      --commit-message 'checkpoint $1 ($RUN)' >/dev/null && \
    hf upload $MODEL /data/outputs/$RUN/checkpoints/$1/pretrained_model . --repo-type model \
      --commit-message 'latest: checkpoint $1 ($RUN)' >/dev/null\"; rc=\$?; docker rm -f push_$RUN >/dev/null 2>&1; exit \$rc" 2>&1 | grep -v -E "^Uploading|^$" | tail -3
  return "${PIPESTATUS[0]}"
}
pending() { for c in "$CK"/[0-9]*; do [ -d "$c" ] && [ ! -f "$c/.uploaded" ] && return 0; done; return 1; }

last_step=""
while true; do
  state=$(on_node "docker inspect -f '{{.State.Running}} {{.State.ExitCode}}' $RUN 2>/dev/null || echo gone" || echo "unknown")
  step=$(on_node "docker logs --tail 50 $RUN 2>&1 | grep -o 'step:[0-9.K]*' | tail -1" 2>/dev/null)
  [ -n "$step" ] && [ "$step" != "$last_step" ] && { log "training $step"; last_step=$step; }
  for c in "$CK"/[0-9]*; do
    [ -d "$c" ] || continue
    d=$(basename "$c")
    [ -f "$c/.uploaded" ] && continue
    [ -f "$c/pretrained_model/model.safetensors" ] && [ -f "$c/pretrained_model/train_config.json" ] || continue
    sleep 30   # let the writer finish
    if push "$d"; then touch "$c/.uploaded"; log "pushed checkpoint $d to $MODEL"
    else log "push of checkpoint $d failed (try $PUSHES) - will retry"; sleep 120; fi
  done
  case "$state" in
    true*) ;;
    unknown) log "cannot reach the node - retrying" ;;
    *)
      if ! pending; then
        [ "$state" = gone ] || { keep_logs; on_node "docker rm $RUN" >/dev/null 2>&1; }
        if [ -f "$CK/$FINAL/.uploaded" ]; then
          # the finished model is public (asked for); private while it trains
          for k in 1 2 3 4 5; do
            on_node "docker run --rm $RUNARGS $IMAGE python -c \"from huggingface_hub import HfApi; HfApi().update_repo_settings('$MODEL', private=False)\"" \
              && { log "$MODEL is public"; break; }
            log "could not make $MODEL public (try $k)"; sleep 120
          done
          log "training ended - done, releasing reservation $JOB"; scancel "$JOB"; exit 0
        fi
        log "training FAILED (exit code ${state#* }) before step $FINAL - end of its log:"
        tail -5 "$TLOG"
        [ "${KEEP_RESERVATION_ON_FAIL:-0}" = 1 ] || { log "releasing reservation $JOB"; scancel "$JOB"; }
        exit 2
      fi ;;
  esac
  if ! squeue -h -j "$JOB" -t RUNNING 2>/dev/null | grep -q . && { sleep 30; ! squeue -h -j "$JOB" -t RUNNING 2>/dev/null | grep -q .; }; then
    log "reservation $JOB has ended (time limit?) - stopping the container"
    keep_logs; on_node "docker stop $RUN; docker rm $RUN" >/dev/null 2>&1
    exit 1
  fi
  sleep 60
done
