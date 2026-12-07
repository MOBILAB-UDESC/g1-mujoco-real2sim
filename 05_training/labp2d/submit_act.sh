#!/usr/bin/env bash
# Train ACT on the LABP2D cluster from this PC (g1-lerobot README part 1, without dsrun): reserve a GPU node with
# SLURM and start act_job.sh, which drives Docker on that node over SSH - the way dsrun/dsbatch work (SLURM
# reserves, Docker runs in an independent SSH session on the node). act_job.sh itself runs on the login node,
# because SLURM commands (scancel) only work there.
# Needs `ssh cmu0` working (g1-lerobot scripts/install-labp2d.sh) and this PC logged in to Hugging Face: the
# token is copied to /mnt/scratch/$USER/.cache/huggingface/token on the cluster (mode 600) for the uploads.
#
#   05_training/labp2d/submit_act.sh start RUN DATASET_REPO MODEL_REPO [STEPS SAVE_FREQ BATCH HOURS]
#   05_training/labp2d/submit_act.sh wait RUN DATASET_REPO MODEL_REPO [STEPS SAVE_FREQ BATCH HOURS]
#        reserve a GPU node now and leave wait_train.sh on the login node: it trains as soon as DATASET_REPO has
#        TRAINING_READY.json and the v3.0 tag on the Hub (scripts/finish_v3.sh) - no SSH from this PC needed after
#   05_training/labp2d/submit_act.sh status RUN         # reservation, controller log, training step, checkpoints
#   05_training/labp2d/submit_act.sh stop RUN           # stop training and release the node
#
# Defaults: 100000 steps, a checkpoint every 20000 (each pushed to MODEL_REPO as it is saved), batch 16, 30 h.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CMD=${1:-}
RUN=${2:-}
[ -n "$CMD" ] && [ -n "$RUN" ] || { sed -n '2,17p' "$0"; exit 1; }
SSH=(ssh -o BatchMode=yes -o ServerAliveInterval=30 cmu0)

copy() {
  "${SSH[@]}" 'mkdir -p /mnt/scratch/$USER/g1_act /mnt/scratch/$USER/.cache/huggingface && chmod 700 /mnt/scratch/$USER/.cache /mnt/scratch/$USER/.cache/huggingface' || exit 1
  # the token travels over SSH stdin, never on a command line
  "${SSH[@]}" 'umask 077; cat > /mnt/scratch/$USER/.cache/huggingface/token' < "$HOME/.cache/huggingface/token" || exit 1
  for f in act_job.sh wait_train.sh; do
    "${SSH[@]}" "cat > /mnt/scratch/\$USER/g1_act/$f && chmod 755 /mnt/scratch/\$USER/g1_act/$f" < "$HERE/$f" || exit 1
  done
}

case "$CMD" in
wait)
  DATASET=$3 MODEL=$4 STEPS=${5:-100000} SAVE=${6:-20000} BATCH=${7:-16} HOURS=${8:-24}
  copy
  "${SSH[@]}" "RUN=$RUN DATASET=$DATASET MODEL=$MODEL STEPS=$STEPS SAVE=$SAVE BATCH=$BATCH HOURS=$HOURS bash -s" <<'EOF'
set -u
if pgrep -u $USER -f "wait_train.sh $RUN " >/dev/null; then echo "wait_train for $RUN is running already:"; pgrep -a -u $USER -f "wait_train.sh $RUN "; exit 0; fi
setsid nohup bash /mnt/scratch/$USER/g1_act/wait_train.sh $RUN $DATASET $MODEL $STEPS $SAVE $BATCH $HOURS > /dev/null 2>&1 < /dev/null &
pid=$!
sleep 20
echo "wait_train pid $pid on $(hostname); log /mnt/scratch/$USER/outputs/$RUN.wait.log"
tail -3 /mnt/scratch/$USER/outputs/$RUN.wait.log
squeue -u $USER -n $RUN -o "%i %N %T %M of %l"
EOF
  ;;
start)
  DATASET=$3 MODEL=$4 STEPS=${5:-100000} SAVE=${6:-20000} BATCH=${7:-16} HOURS=${8:-30}
  copy
  "${SSH[@]}" "RUN=$RUN DATASET=$DATASET MODEL=$MODEL STEPS=$STEPS SAVE=$SAVE BATCH=$BATCH HOURS=$HOURS bash -s" <<'EOF'
set -u
if squeue -u $USER -h -n $RUN -o %i | grep -q .; then echo "a reservation named $RUN exists already:"; squeue -u $USER -n $RUN; exit 0; fi
node=""
for n in cmu4 cmu5; do sinfo -h -N -n $n -o %T | grep -q idle && { node=$n; break; }; done
[ -n "$node" ] || { echo "no idle GPU node right now:"; sinfo -N -n cmu4,cmu5; exit 2; }
J=$(salloc --no-shell -J $RUN -w $node --cpus-per-task=32 --mem=128G --time=$HOURS:00:00 2>&1 | grep -oP "Granted job allocation \K[0-9]+")
[ -n "$J" ] || { echo "the reservation failed"; exit 2; }
nohup bash /mnt/scratch/$USER/g1_act/act_job.sh $J $node $RUN $DATASET $MODEL $STEPS $SAVE $BATCH > /dev/null 2>&1 < /dev/null &
echo "reservation $J on $node for $HOURS h; controller pid $! on $(hostname); log /mnt/scratch/$USER/outputs/$RUN.job.log"
EOF
  ;;
status)
  "${SSH[@]}" "RUN=$RUN bash -s" <<'EOF'
squeue -u $USER -n $RUN -o "%i %N %T %M of %l" 2>&1
pgrep -a -u $USER -f "(wait_train|act_job).sh .*$RUN " | cut -c1-120
tail -4 /mnt/scratch/$USER/outputs/$RUN.wait.log 2>/dev/null
tail -6 /mnt/scratch/$USER/outputs/$RUN.job.log 2>/dev/null
echo "checkpoints: $(ls /mnt/scratch/$USER/outputs/$RUN/checkpoints 2>/dev/null | tr '\n' ' ')"
EOF
  ;;
stop)
  "${SSH[@]}" "RUN=$RUN bash -s" <<'EOF'
node=$(squeue -u $USER -h -n $RUN -o %N)
pkill -u $USER -f "wait_train.sh $RUN "
pkill -u $USER -f "act_job.sh [0-9]+ [a-z0-9]+ $RUN "
[ -n "$node" ] && ssh -o BatchMode=yes -o StrictHostKeyChecking=no $node "docker stop $RUN; docker rm $RUN" >/dev/null 2>&1
scancel -n $RUN -u $USER && echo "stopped $RUN"
EOF
  ;;
*) sed -n '2,17p' "$0"; exit 1 ;;
esac
