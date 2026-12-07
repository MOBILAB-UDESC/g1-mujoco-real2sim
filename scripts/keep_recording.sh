#!/usr/bin/env bash
# Keep the v3 dataset recording alive: if it is not finished and not running, start it again (finished parts are
# kept, the part in progress starts over). Also keeps the disk guard running. Meant for cron, which runs it every
# 10 minutes and after a reboot, so a crash, a reboot or a dropped connection never stops the recording for long:
#
#   crontab -l                                   # shows the two lines installed for this
#   */10 * * * * "<repo>/scripts/keep_recording.sh" >> "<repo>/logs/keep_recording.log" 2>&1
#   @reboot sleep 120; "<repo>/scripts/keep_recording.sh" >> "<repo>/logs/keep_recording.log" 2>&1
#
# To stop for good: crontab -r (removes all cron lines of this user), then kill -- -"$(cat logs/rec_v3.pid)".
set -u
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO" || exit 1
OUT="$REPO/datasets/parts_v3"
[ -f "$OUT/ALL_DONE" ] && [ -f "$REPO/logs/finish_v3/report.md" ] && exit 0
# cron has no desktop session variables: systemd-run --user (the memory limits) needs them
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
export DBUS_SESSION_BUS_ADDRESS="${DBUS_SESSION_BUS_ADDRESS:-unix:path=$XDG_RUNTIME_DIR/bus}"
export PATH="$PATH:/usr/local/bin:/usr/bin:/bin"

alive() { [ -f "logs/$1.pid" ] && kill -0 "$(cat "logs/$1.pid")" 2>/dev/null; }

if ! alive rec_v3; then
  echo "[keep] $(date '+%F %T') recording not running - starting it"
  rm -f logs/rec_v3.pid
  scripts/run_forever.sh rec_v3 "[ -f '$OUT/ALL_DONE' ]" -- env EPISODES=160 PART=5 LONG=40 LONG_PART=2 CYCLES="3 8" \
      JOBS=2 SIM_ARGS="--background mix" 04_recording/record_offline_parts.sh "$OUT"
fi
if ! alive upload; then          # uploads finished parts to the Hub (waits while not logged in)
  rm -f logs/upload.pid
  scripts/run_forever.sh upload "[ -f '$REPO/logs/finish_v3/merged' ] || { [ -f '$OUT/ALL_DONE' ] && [ \$(ls '$OUT'/part_*/UPLOADED 2>/dev/null | wc -l) -ge \$(ls -d '$OUT'/part_*/ | wc -l) ]; }" \
      -- scripts/upload_parts.sh "$OUT"
fi
if ! alive finish_v3; then        # after the recording: check, re-record, merge, publish, train on LABP2D
  rm -f logs/finish_v3.pid
  scripts/run_forever.sh finish_v3 "[ -f '$REPO/logs/finish_v3/report.md' ]" -- scripts/finish_v3.sh
fi
if ! { [ -f logs/disk_guard.pid ] && kill -0 "$(cat logs/disk_guard.pid)" 2>/dev/null; }; then
  setsid nohup bash logs/disk_guard.sh >> logs/disk_guard.log 2>&1 < /dev/null &
  echo $! > logs/disk_guard.pid
  echo "[keep] $(date '+%F %T') disk guard started"
fi
