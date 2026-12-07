#!/usr/bin/env bash
# Run a resumable job in the background until it reports success, restarting it after any failure (lost
# internet, a crash, a killed process). It runs in its own session (setsid + nohup), so it keeps going when the
# terminal, the SSH connection or the Claude session goes away.
#
#   scripts/run_forever.sh NAME DONE_TEST -- COMMAND [ARGS...]
#     NAME       log + pid files: logs/NAME.log, logs/NAME.pid
#     DONE_TEST  shell test that is true once the job is complete, e.g. '[ -f datasets/parts_v3/ALL_DONE ]'
#
#   scripts/run_forever.sh rec_v3 '[ -f datasets/parts_v3/ALL_DONE ]' -- 04_recording/record_offline_parts.sh
#   tail -f logs/rec_v3.log                  # follow it
#   kill -- -"$(cat logs/rec_v3.pid)"        # stop it and the attempt in progress (whole process group)
#
# The job itself must be resumable (record_offline_parts.sh skips finished parts; downloads use curl -C -).
# Between attempts it waits 30 s, doubling up to 10 min. With NET_CHECK=<url> it first waits until that URL
# answers (for jobs that need the internet).
set -u
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NAME="$1"; DONE_TEST="$2"; shift 2
[ "${1:-}" = "--" ] && shift
mkdir -p "$REPO/logs"
LOG="$REPO/logs/$NAME.log" PID="$REPO/logs/$NAME.pid"

if [ -z "${RUN_FOREVER_CHILD:-}" ]; then
  if [ -f "$PID" ] && kill -0 "$(cat "$PID")" 2>/dev/null; then
    echo "$NAME is already running (pid $(cat "$PID")); log: $LOG"
    exit 0
  fi
  RUN_FOREVER_CHILD=1 setsid nohup "$0" "$NAME" "$DONE_TEST" -- "$@" >> "$LOG" 2>&1 < /dev/null &
  echo $! > "$PID"
  echo "$NAME started in the background (pid $!); log: $LOG"
  exit 0
fi

cd "$REPO" || exit 1
trap 'kill 0' TERM INT
wait_s=30 attempt=0
while ! eval "$DONE_TEST"; do
  attempt=$((attempt + 1))
  if [ -n "${NET_CHECK:-}" ]; then
    until curl -s -m 10 -o /dev/null "$NET_CHECK"; do
      echo "[run_forever] $(date '+%F %T') no internet - waiting"; sleep 60
    done
  fi
  echo "[run_forever] $(date '+%F %T') attempt $attempt: $*"
  "$@"
  rc=$?
  eval "$DONE_TEST" && break
  echo "[run_forever] $(date '+%F %T') attempt $attempt ended with code $rc, not done yet - retrying in ${wait_s}s"
  sleep "$wait_s"
  wait_s=$((wait_s * 2 > 600 ? 600 : wait_s * 2))
done
echo "[run_forever] $(date '+%F %T') $NAME done"
rm -f "$PID"
