#!/usr/bin/env bash
# Wait until a dataset is published and marked ready on the Hugging Face Hub, then reserve a GPU node, train ACT on
# it and push every checkpoint as it is saved (act_job.sh). Runs on the LABP2D login node (nohup, started by
# submit_act.sh wait ...), so nothing has to reach the cluster after it is started - this PC can go offline or onto
# a network without SSH.
#
#   wait_train.sh RUN DATASET_REPO MODEL_REPO STEPS SAVE_FREQ BATCH HOURS
#
# Ready = DATASET_REPO has TRAINING_READY.json at its root (scripts/finish_v3.sh uploads it last, after every check
# passed) and the v3.0 tag. Polled over HTTPS every 10 min with the token in /mnt/scratch/$USER/.cache/huggingface.
# A node is reserved only once the dataset is ready, and only when it can run the training now: SLURM can give
# CPUS cpus and MEM of memory, and its GPU (not managed by SLURM, shared) has GPU_MB free. LABP2D rules (2026-11-22):
# at most 1 day per job, and an idle multi-day reservation was cancelled by the admins - so HOURS <= 24 and no
# holding. If the reservation ends before training is done another one is taken and training resumes from the last
# checkpoint. A training that fails is retried (resumed) up to 3 times.
# Log: /mnt/scratch/$USER/outputs/RUN.wait.log ; act_job.sh logs to RUN.job.log.
set -u
RUN=$1 DATASET=$2 MODEL=$3 STEPS=$4 SAVE=$5 BATCH=$6 HOURS=$7
DATA=/mnt/scratch/$USER
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG=$DATA/outputs/$RUN.wait.log
mkdir -p "$DATA/outputs"
exec >> "$LOG" 2>&1
log() { echo "[wait_train] $(date "+%F %T") $*" >&2; }
NODES=${NODES:-cmu4 cmu5}          # GPU nodes that mount /mnt/scratch and have the lerobot-gpu image
CPUS=${CPUS:-16} MEM_GB=${MEM_GB:-64} GPU_MB=${GPU_MB:-16000}
[ "$HOURS" -le 24 ] || { log "HOURS=$HOURS is over the 1-day limit - using 24"; HOURS=24; }

# curl config holding the auth header: the token never appears on a command line (curl 7.29 has no -H @file)
CURLCFG=$DATA/.cache/huggingface/curl_auth
( umask 077; printf 'header = "Authorization: Bearer %s"\n' "$(cat "$DATA/.cache/huggingface/token")" > "$CURLCFG" )
hub() { curl -sS -K "$CURLCFG" --max-time 60 "$@"; }

ready() {
  hub -f -o /dev/null "https://huggingface.co/datasets/$DATASET/resolve/main/TRAINING_READY.json" 2>/dev/null || return 1
  hub "https://huggingface.co/api/datasets/$DATASET/refs" 2>/dev/null | grep -q '"name":"v3.0"'
}

fits() {   # node -> 0 if SLURM can give CPUS / MEM_GB now and its GPU has GPU_MB free; says why not otherwise
  local n=$1 info cpu_free mem_free gpu_free
  info=$(scontrol show node "$n" 2>/dev/null)
  echo "$info" | grep -q -E "State=(IDLE|MIXED)" || { echo "$n: $(echo "$info" | grep -o -E "State=[^ ]*")"; return 1; }
  cpu_free=$(( $(echo "$info" | grep -oP "CPUTot=\K[0-9]+") - $(echo "$info" | grep -oP "CPUAlloc=\K[0-9]+") ))
  mem_free=$(( ($(echo "$info" | grep -oP "RealMemory=\K[0-9]+") - $(echo "$info" | grep -oP "AllocMem=\K[0-9]+")) / 1024 ))
  [ "$cpu_free" -ge "$CPUS" ] || { echo "$n: $cpu_free cpus free"; return 1; }
  [ "$mem_free" -ge "$MEM_GB" ] || { echo "$n: $mem_free GB free"; return 1; }
  gpu_free=$(timeout 30 ssh -o BatchMode=yes -o StrictHostKeyChecking=no "$n" \
    "nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits" 2>/dev/null | awk -F, '{print $1 - $2; exit}')
  [ "${gpu_free:-0}" -ge "$GPU_MB" ] || { echo "$n: GPU ${gpu_free:-?} MB free (other users)"; return 1; }
}

reservation() {   # prints "JOB NODE" of a running reservation named RUN, taking one when a node can run us now
  local j n why
  while true; do
    read -r j n < <(squeue -u "$USER" -h -n "$RUN" -t RUNNING -o "%i %N")
    [ -n "${j:-}" ] && { echo "$j $n"; return; }
    for j in $(squeue -u "$USER" -h -n "$RUN" -t PENDING -o %i); do scancel "$j"; log "cancelled pending request $j"; done
    why=""
    for n in $NODES; do
      w=$(fits "$n") || { why="$why; $w"; continue; }
      j=$(salloc --no-shell -J "$RUN" -w "$n" --cpus-per-task="$CPUS" --mem="${MEM_GB}G" --time="$HOURS:00:00" \
          --immediate=60 2>&1 | grep -oP "Granted job allocation \K[0-9]+")
      [ -n "$j" ] && { log "reserved $n for $HOURS h (job $j)"; echo "$j $n"; return; }
      why="$why; $n: salloc refused"
    done
    log "no GPU node can run the training now (${why#; }) - retrying in 10 min"; sleep 600
  done
}

log "start: $RUN, waiting for $DATASET to be ready; then $STEPS steps, checkpoint every $SAVE, batch $BATCH -> $MODEL"
n=0
until ready; do
  n=$((n + 1)); [ $((n % 6)) = 1 ] && log "dataset not ready yet"
  sleep 600
done
log "dataset is ready - training"

fails=0
while true; do
  read -r JOB NODE < <(reservation)
  KEEP_RESERVATION_ON_FAIL=1 bash "$HERE/act_job.sh" "$JOB" "$NODE" "$RUN" "$DATASET" "$MODEL" "$STEPS" "$SAVE" "$BATCH"
  rc=$?
  case $rc in
    0) log "training done, every checkpoint pushed to $MODEL, reservation released"; exit 0 ;;
    1) log "reservation ended before training finished - taking it again and resuming" ;;
    *) fails=$((fails + 1))
       if [ "$fails" -gt 3 ]; then log "training failed $fails times - giving up, releasing $JOB"; scancel "$JOB"; exit 1; fi
       log "training failed (attempt $fails) - retrying from the last checkpoint in 5 min"; sleep 300 ;;
  esac
done
