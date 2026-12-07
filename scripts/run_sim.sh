#!/usr/bin/env bash
# Start the MuJoCo G1 that xr_teleoperate --sim talks to. Extra args go to g1_xr_sim.py:
#   scripts/run_sim.sh                          stage 1: demo table, stereo head camera
#   scripts/run_sim.sh --addon wrist_cameras    stage 2: + gloved hands and D405 wrist cameras
#   scripts/run_sim.sh --scene lab              stage 3: the real2sim lab task (includes the wrist cameras)
#   scripts/run_sim.sh --scene lab --randomize  ... with randomised objects / lights for data collection
set -e
source "$(dirname "${BASH_SOURCE[0]}")/env.sh" ""  # "" = env from G1_ENV (default g1sim), not our args
# Offscreen rendering (the robot's cameras, the splat background) on a GPU that does not drive the monitor, when
# the PC has one: on the screen's GPU it can starve the desktop (it froze the lab PC). The viewer windows stay
# on the screen's GPU. Override with MUJOCO_GL / MUJOCO_EGL_DEVICE_ID.
if [ -z "${MUJOCO_EGL_DEVICE_ID:-}" ]; then
  dev="$(python "$REPO/scripts/pick_egl_device.py" 2>/dev/null)"
  if [ -n "$dev" ]; then
    export MUJOCO_GL="${MUJOCO_GL:-egl}" MUJOCO_EGL_DEVICE_ID="$dev"
    echo "[run_sim] offscreen rendering on EGL device $dev (a GPU without a monitor)"
  fi
fi
exec python -u "$REPO/01_teleop/g1sim/g1_xr_sim.py" "$@"
