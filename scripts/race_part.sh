#!/usr/bin/env bash
# Record one stubborn part with several differently-seeded workers at once; the first that records all its
# episodes becomes the part (its folder replaces datasets/parts_v3/part_NN and gets DONE), the others are stopped.
# The regular recorder (rec_v3) keeps trying the part too; if it wins, the race just stops.
#
#   scripts/race_part.sh 49 [WORKERS]       (default 3; log: logs/race_part_49.log)
# Each worker needs ~1.7 GB: in a systemd scope give MemoryHigh >= 2 GB per worker (5 GB for 3 was oom-killed).
set -u
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="$REPO/datasets/parts_v3"
I=$1 W=${2:-3}
NAME=$(printf "part_%02d" "$I")
RACE="$REPO/datasets/race_$NAME"
mkdir -p "$RACE"
log() { echo "[race] $(date '+%F %T') $*"; }
read -r SX SY SZ SIMSEED COUNT CMIN CMAX < <(python3 - "$OUT/schedule.json" "$I" <<'PY'
import json, sys
part = json.load(open(sys.argv[1]))["parts"][int(sys.argv[2])]
print(*part["scale"], part["sim_seed"], len(part["scenes"]), *part.get("cycles", [1, 1]))
PY
)
EGL=$(source "$REPO/scripts/env.sh" g1lab >/dev/null 2>&1; python "$REPO/scripts/pick_egl_device.py")
log "$NAME: $W workers, $COUNT episodes of $CMIN-$CMAX cycles each, box scale $SX $SY $SZ, EGL device $EGL"

pids=()
for k in $(seq 1 "$W"); do
  # free box placement (reachable area), seeds no other run used
  python3 - "$OUT/schedule.json" "$I" "$RACE/w$k.scenes.json" "$k" <<'PY'
import json, sys
part = json.load(open(sys.argv[1]))["parts"][int(sys.argv[2])]
k = int(sys.argv[4])
json.dump([{kk: v for kk, v in dict(sc, seed=sc["seed"] + 7000003 * k).items() if kk not in ("cell", "face")}
           for sc in part["scenes"]], open(sys.argv[3], "w"))
PY
  rm -rf "$RACE/w$k"
  ( cd "$REPO/04_recording" && source "$REPO/scripts/env.sh" g1lab >/dev/null 2>&1 && export MUJOCO_EGL_DEVICE_ID="$EGL" \
      OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 && \
    exec nice -n 19 ionice -c2 -n7 python -u -m g1lab.scripted.box_into_box --offline --scenes "$RACE/w$k.scenes.json" \
      --root "$RACE/w$k" --repo-id local/sim_scripted_v3 --seed $((SIMSEED + 900000 * k)) --wrap-scale "$SX" "$SY" "$SZ" \
      --cycles "$CMIN" "$CMAX" --sim-args "--background mix" --max-attempts 400 --log "$RACE/attempts.jsonl" \
      --tag "${NAME}_w$k" ) > "$RACE/w$k.log" 2>&1 &
  pids+=($!)
  sleep 20   # stagger the start-up
done

stop_all() { for p in "${pids[@]}"; do pkill -TERM -P "$p" 2>/dev/null; kill "$p" 2>/dev/null; done; }
trap 'stop_all; exit 1' TERM INT
while true; do
  [ -f "$OUT/$NAME/DONE" ] && { log "$NAME was recorded by the regular recorder - stopping the race"; stop_all; exit 0; }
  alive=0
  for k in $(seq 1 "$W"); do
    p=${pids[$((k - 1))]}
    if kill -0 "$p" 2>/dev/null; then alive=$((alive + 1)); continue; fi
    [ -f "$RACE/w$k/meta/info.json" ] || continue
    n=$(python3 -c "import json; print(json.load(open('$RACE/w$k/meta/info.json'))['total_episodes'])")
    if [ "$n" = "$COUNT" ]; then
      log "worker $k recorded all $COUNT episodes - it becomes $NAME"
      stop_all
      pkill -f -- "--root $OUT/$NAME --repo-id"   # the regular recorder's try of this part
      sleep 5
      rm -rf "${OUT:?}/$NAME"; mv "$RACE/w$k" "$OUT/$NAME"; touch "$OUT/$NAME/DONE"
      cp "$RACE/w$k.log" "$OUT/$NAME.log"
      log "$NAME done ($(grep -c SUCCESS "$OUT/$NAME.log") successes) - the recorder finishes the run on its next pass"
      exit 0
    fi
  done
  if [ "$alive" = 0 ]; then log "every worker ended without $COUNT episodes"; exit 2; fi
  sleep 30
done
