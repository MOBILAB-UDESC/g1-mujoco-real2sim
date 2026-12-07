#!/usr/bin/env bash
# Record a balanced scripted dataset with the frame-exact offline recorder, several parts at a time.
# No simulator process and no DDS: each part is one `box_into_box --offline --root` process that steps the
# physics itself and renders the three cameras (sizes, splat background, effects, JPEG) for every frame, so
# a slow PC records slower but never drops or repeats a frame. Run it again to continue: finished parts are skipped.
#
#   04_recording/record_offline_parts.sh [OUT_DIR]            (default datasets/parts_v3)
#
#   EPISODES=120 PART=5            single-cycle episodes, and how many per part (a part = one box size)
#   LONG=40 LONG_PART=2 CYCLES="3 8"   long episodes (several pick-and-places in one recording)
#   JOBS=2                         parts recorded at the same time (each ~1 GB RAM, 1-2 cores, lowest priority)
#   SIM_ARGS="--background mix"    extra simulator flags for every part
#   EGL_DEVICE=1                   GPU for the offscreen rendering (MUJOCO_EGL_DEVICE_ID). Default: picked by
#                                  scripts/pick_egl_device.py - a GPU with no monitor connected. Rendering on the
#                                  screen's GPU starves the desktop (it froze the lab PC twice).
#   MEM_HIGH=6G MEM_MAX=7G         memory for all parts together (systemd scope; a part needs ~2 GB + file cache):
#   CPU_QUOTA=400%                 above MEM_HIGH the kernel trims the file cache, at MEM_MAX it stops the
#                                  recording - never the desktop
#
# Files in OUT_DIR: schedule.json, part_NN/ (a LeRobot dataset; DONE when complete), attempts.jsonl, part_NN.log
# Afterwards: 05_training/merge_datasets.py --out datasets/sim_scripted_v3 OUT_DIR/part_*  joins the parts.
set -u
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="$(realpath -m "${1:-$REPO/datasets/parts_v3}")"   # absolute: parts run python from 04_recording
EPISODES="${EPISODES:-120}" PART="${PART:-5}" LONG="${LONG:-40}" LONG_PART="${LONG_PART:-2}" CYCLES="${CYCLES:-3 8}"
JOBS="${JOBS:-2}" SIM_ARGS="${SIM_ARGS:---background mix}"
EGL_DEVICE="${EGL_DEVICE:-$( (source "$REPO/scripts/env.sh" g1lab >/dev/null 2>&1; python "$REPO/scripts/pick_egl_device.py") )}" MEM_HIGH="${MEM_HIGH:-7G}" MEM_MAX="${MEM_MAX:-8704M}" CPU_QUOTA="${CPU_QUOTA:-400%}"
# (without a user session - e.g. started by cron after a reboot before anyone logged in - no limits are possible)
if [ -z "${RECORD_IN_SCOPE:-}" ] && command -v systemd-run >/dev/null && systemctl --user is-system-running >/dev/null 2>&1; then
  RECORD_IN_SCOPE=1 exec systemd-run --user --scope --quiet -p MemoryHigh="$MEM_HIGH" -p MemoryMax="$MEM_MAX" -p MemorySwapMax=0 \
      -p CPUQuota="$CPU_QUOTA" env RECORD_IN_SCOPE=1 "$0" "$@"
fi
mkdir -p "$OUT"
SCHED="$OUT/schedule.json"
lab() { ( source "$REPO/scripts/env.sh" g1lab >/dev/null 2>&1; cd "$REPO/04_recording"; export MUJOCO_GL=egl
          [ -n "$EGL_DEVICE" ] && export MUJOCO_EGL_DEVICE_ID="$EGL_DEVICE"; "$@" ); }

# shellcheck disable=SC2086
[ -f "$SCHED" ] || lab python -m g1lab.scripted.schedule --episodes "$EPISODES" --part "$PART" \
    --long-episodes "$LONG" --long-part "$LONG_PART" --cycles $CYCLES --out "$SCHED"
N=$(python3 -c "import json; print(len(json.load(open('$SCHED'))['parts']))")

record_part() {
  local i=$1 NAME P
  NAME=$(printf "part_%02d" "$i")
  P="$OUT/$NAME"
  [ -f "$P/DONE" ] && return 0
  rm -rf "$P"
  # a part that keeps failing gets other scenes: the same seeds would fail the same way every time (runs are
  # deterministic). From its 3rd failed run new seeds, from its 6th also any box cell and face (reachable area).
  local fails; fails=$(cat "$OUT/$NAME.fails" 2>/dev/null || echo 0)
  python3 - "$SCHED" "$i" "$OUT/$NAME.scenes.json" "$fails" <<'PY'
import json, sys
part = json.load(open(sys.argv[1]))["parts"][int(sys.argv[2])]
fails = int(sys.argv[4])
scenes, sim_seed = part["scenes"], part["sim_seed"]
if fails >= 3:
    sim_seed += 1000 * fails
    scenes = [dict(sc, seed=sc["seed"] + 100003 * fails) for sc in scenes]
if fails >= 6:
    scenes = [{k: v for k, v in sc.items() if k not in ("cell", "face")} for sc in scenes]
json.dump(scenes, open(sys.argv[3], "w"))
print(*part["scale"], sim_seed, len(scenes), *part.get("cycles", [1, 1]), file=open(sys.argv[3] + ".args", "w"))
PY
  read -r SX SY SZ SIMSEED COUNT CMIN CMAX < "$OUT/$NAME.scenes.json.args"
  # shellcheck disable=SC2086
  lab nice -n 19 ionice -c2 -n7 python -u -m g1lab.scripted.box_into_box --offline --scenes "$OUT/$NAME.scenes.json" --root "$P" \
      --repo-id local/sim_scripted_v3 --seed "$SIMSEED" --wrap-scale "$SX" "$SY" "$SZ" --cycles "$CMIN" "$CMAX" \
      --sim-args "$SIM_ARGS" --log "$OUT/attempts.jsonl" --tag "$NAME" > "$OUT/$NAME.log" 2>&1 \
    && python3 -c "import json, sys; sys.exit(0 if json.load(open('$P/meta/info.json'))['total_episodes'] == $COUNT else 1)" \
    && touch "$P/DONE"
  [ -f "$P/DONE" ] || echo $((fails + 1)) > "$OUT/$NAME.fails"
  echo "[rec] $NAME $([ -f "$P/DONE" ] && echo finished || echo NOT finished) at $(date +%H:%M)" \
       "($(ls "$OUT"/part_*/DONE 2>/dev/null | wc -l)/$N parts done)"
}

running=0
for i in $(seq 0 $((N - 1))); do
  record_part "$i" &
  running=$((running + 1))
  if [ "$running" -ge "$JOBS" ]; then
    wait -n
    running=$((running - 1))
  fi
done
wait
if [ "$(ls "$OUT"/part_*/DONE 2>/dev/null | wc -l)" -eq "$N" ]; then echo "[rec] all $N parts are done"; touch "$OUT/ALL_DONE"; else exit 1; fi
