"""Does the real G1 turn its waist from rt/arm_sdk while Unitree's walking controller stands it? Measure it.

On the real robot, `run_act.py --motion` / `eval_g1.py --motion=true --waist=true` moved the arms but not the
waist, while debug mode (rt/lowcmd) moved it. The simulator cannot tell why: its emulated motion controller
always lets rt/arm_sdk turn the waist. This script finds out on the robot, with a slow, small waist swing.

    # robot standing in Unitree's walking mode (the mode run_act --motion uses), on the gantry, e-stop in hand
    python 05_training/tools/waist_probe.py --iface eth0                    # all message layouts, +-0.15 rad
    python 05_training/tools/waist_probe.py --iface eth0 --layouts unitree --amp 0.1 --log /tmp/waist.csv

For each message layout it: ramps the rt/arm_sdk weight 0 -> 1 while holding the measured arms and waist,
swings the waist yaw target +-amp in a slow sine (--period s, --cycles times), holds, and ramps the weight back
to 0 so Unitree's controller has the upper body again. Ctrl-C at any point jumps to that release.

Layouts (motor_cmd of the rt/arm_sdk LowCmd):
  xr       what run_act / eval_g1 send today: all 29 motors filled (legs and waist at kp 300 / kd 3, the arms
           with xr_teleoperate's gains), xr_teleoperate's G1_29_ArmController in motion mode.
  unitree  Unitree's own example (unitree_sdk2_python/example/g1/high_level/g1_arm7_sdk_dds_example.py):
           only motors 12-28 (waist yaw/roll/pitch + arms) at kp 60 / kd 1.5, the legs left at zero.
  mid      motors 12-28 only (legs zero), arms with xr_teleoperate's gains, waist yaw kp 150 / kd 2.

The report per layout: how much of the commanded swing the waist followed (gain, 1 = all of it), the lag, the
largest error and the waist torque estimate. "FOLLOWS" means gain > 0.6. Also printed: the motion-switcher
mode, the walking controller's FSM id and mode, and lowstate's mode_machine - send that output back.
"""

from __future__ import annotations

import argparse
import csv
import os
import signal
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                                "04_recording"))
from g1lab.robot_io import ARM_SDK_LAYOUTS, arm_sdk_gains as gains  # noqa: E402

WAIST_YAW = 12
ARMS = list(range(15, 29))
WEIGHT = 29
HZ = 50.0


def analyse(t, cmd, meas):
    """Gain (least-squares slope of measured vs commanded swing, after the best lag), lag [s], max error."""
    t, cmd, meas = map(np.asarray, (t, cmd, meas))
    c, m = cmd - cmd[0], meas - meas[0]
    if np.ptp(c) < 1e-3:
        return dict(gain=0.0, lag=0.0, max_err=float(np.max(np.abs(meas - cmd))))
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 1.0 / HZ
    best = (-np.inf, 0, 0.0)
    for k in range(0, min(len(c) // 4, int(1.0 / dt))):    # lags up to 1 s
        cc, mm = c[: len(c) - k], m[k:]
        g = float(cc @ mm / max(cc @ cc, 1e-12))
        r = -float(np.mean((mm - g * cc) ** 2))
        if r > best[0]:
            best = (r, k, g)
    return dict(gain=best[2], lag=best[1] * dt, max_err=float(np.max(np.abs(meas - cmd))))


class Probe:
    def __init__(self, iface, domain):
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
        from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
        from unitree_sdk2py.utils.crc import CRC
        ChannelFactoryInitialize(domain, iface)
        self.new_cmd = unitree_hg_msg_dds__LowCmd_
        self.crc = CRC()
        self.pub = ChannelPublisher("rt/arm_sdk", LowCmd_)
        self.pub.Init()
        self.state = None
        self.sub = ChannelSubscriber("rt/lowstate", LowState_)
        self.sub.Init(self._on_state, 10)
        self.stop = False

    def _on_state(self, msg):
        self.state = msg

    def wait_state(self, timeout=5.0):
        t_end = time.time() + timeout
        while self.state is None:
            if time.time() > t_end:
                sys.exit("no rt/lowstate - wrong --iface / --domain, or the robot is off")
            time.sleep(0.05)

    def q(self):
        return np.array([self.state.motor_state[i].q for i in range(29)])

    def report_modes(self):
        print(f"[probe] lowstate mode_machine={self.state.mode_machine} mode_pr={self.state.mode_pr}")
        try:
            from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient
            ms = MotionSwitcherClient()
            ms.SetTimeout(3.0)
            ms.Init()
            print(f"[probe] motion switcher CheckMode: {ms.CheckMode()}")
        except Exception as err:   # noqa: BLE001 - informational only
            print(f"[probe] motion switcher: {err}")
        try:
            from unitree_sdk2py.g1.loco.g1_loco_client import LocoClient
            loco = LocoClient()
            loco.SetTimeout(3.0)
            loco.Init()
            print(f"[probe] loco GetFsmId: {loco.GetFsmId()}")
            if hasattr(loco, "GetFsmMode"):
                print(f"[probe] loco GetFsmMode: {loco.GetFsmMode()}")
        except Exception as err:   # noqa: BLE001
            print(f"[probe] loco client: {err}")

    def send(self, layout, q_hold, waist_target, weight):
        msg = self.new_cmd()
        msg.mode_pr = 0
        msg.mode_machine = self.state.mode_machine
        for i in range(29):
            g = gains(layout, i)
            if g is None:
                continue
            mc = msg.motor_cmd[i]
            mc.mode = 1
            mc.q = float(waist_target if i == WAIST_YAW else q_hold[i])
            mc.dq, mc.tau = 0.0, 0.0
            mc.kp, mc.kd = g
        msg.motor_cmd[WEIGHT].q = float(np.clip(weight, 0.0, 1.0))
        msg.crc = self.crc.Crc(msg)
        self.pub.Write(msg)

    def run_layout(self, layout, amp, period, cycles, ramp, writer):
        q0 = self.q()
        w0 = q0[WAIST_YAW]
        rows = []
        n_ramp, n_swing, n_hold = int(ramp * HZ), int(period * cycles * HZ), int(1.0 * HZ)
        print(f"[probe] {layout}: weight 0 -> 1 over {ramp:.1f} s, then waist {w0:+.3f} +- {amp:.2f} rad "
              f"({cycles} x {period:.0f} s)")
        t0, k = time.perf_counter(), 0
        phase = "ramp"
        try:
            for k in range(n_ramp + n_swing + n_hold):
                if self.stop:
                    break
                if k < n_ramp:
                    phase, weight, target = "ramp", (k + 1) / n_ramp, w0
                elif k < n_ramp + n_swing:
                    s = (k - n_ramp) / HZ
                    phase, weight, target = "swing", 1.0, w0 + amp * np.sin(2 * np.pi * s / period)
                else:
                    phase, weight, target = "hold", 1.0, w0
                self.send(layout, q0, target, weight)
                q = self.q()
                row = dict(layout=layout, t=round(time.perf_counter() - t0, 4), phase=phase, weight=weight,
                           waist_cmd=target, waist_meas=q[WAIST_YAW], waist_tau=self.state.motor_state[WAIST_YAW].tau_est,
                           arm_err=float(np.max(np.abs(q[ARMS] - q0[ARMS]))))
                rows.append(row)
                if writer:
                    writer.writerow(row)
                time.sleep(max(0.0, t0 + (k + 1) / HZ - time.perf_counter()))
        finally:
            self.release(layout, q0, ramp)
        sw = [r for r in rows if r["phase"] == "swing"]
        if not sw:
            print(f"[probe] {layout}: stopped before the swing")
            return None
        res = analyse([r["t"] for r in sw], [r["waist_cmd"] for r in sw], [r["waist_meas"] for r in sw])
        res.update(layout=layout, tau_max=float(max(abs(r["waist_tau"]) for r in sw)),
                   arm_err=float(max(r["arm_err"] for r in sw)))
        verdict = "FOLLOWS" if res["gain"] > 0.6 else ("partly" if res["gain"] > 0.2 else "DOES NOT FOLLOW")
        print(f"[probe] {layout}: waist {verdict} - gain {res['gain']:.2f}, lag {res['lag'] * 1000:.0f} ms, "
              f"max error {res['max_err']:.3f} rad, |tau| max {res['tau_max']:.1f} Nm, arms held within "
              f"{res['arm_err']:.3f} rad")
        return res

    def release(self, layout, q0, seconds):
        """Waist back to where it started, then the weight 1 -> 0 (Unitree's controller takes over)."""
        w_now = self.q()[WAIST_YAW]
        n = max(1, int(seconds * HZ))
        for k in range(1, n + 1):
            self.send(layout, q0, w_now + (q0[WAIST_YAW] - w_now) * k / n, 1.0)
            time.sleep(1.0 / HZ)
        for k in range(1, n + 1):
            self.send(layout, q0, q0[WAIST_YAW], 1.0 - k / n)
            time.sleep(1.0 / HZ)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--iface", default=None, help="network interface to the robot (e.g. eth0, enp3s0)")
    p.add_argument("--domain", type=int, default=0)
    p.add_argument("--layouts", default=",".join(ARM_SDK_LAYOUTS))
    p.add_argument("--amp", type=float, default=0.15, help="rad, waist swing amplitude (at most 0.3)")
    p.add_argument("--period", type=float, default=8.0, help="s per swing")
    p.add_argument("--cycles", type=int, default=1)
    p.add_argument("--ramp", type=float, default=2.0, help="s for the weight ramps")
    p.add_argument("--log", default=None, help="CSV with every sample")
    p.add_argument("--yes", action="store_true", help="skip the confirmation")
    a = p.parse_args(argv)
    amp = float(np.clip(a.amp, 0.0, 0.3))
    print(__doc__.split("\n\n")[0])
    if not a.yes and input("Robot standing in walking mode, on the gantry, area clear, e-stop in hand? "
                           "Type 'yes': ").strip().lower() != "yes":
        sys.exit("aborted")
    probe = Probe(a.iface, a.domain)
    probe.wait_state()
    probe.report_modes()

    def on_sigint(sig, frame):
        print("\n[probe] Ctrl-C: releasing", flush=True)
        probe.stop = True

    signal.signal(signal.SIGINT, on_sigint)
    f = open(a.log, "w", newline="") if a.log else None
    writer = None
    if f:
        writer = csv.DictWriter(f, ["layout", "t", "phase", "weight", "waist_cmd", "waist_meas", "waist_tau", "arm_err"])
        writer.writeheader()
    results = []
    try:
        for layout in [s.strip() for s in a.layouts.split(",") if s.strip()]:
            if probe.stop:
                break
            results.append(probe.run_layout(layout, amp, a.period, a.cycles, a.ramp, writer))
            time.sleep(1.0)
    finally:
        if f:
            f.close()
    print("\n[probe] summary (send this back):")
    for r in results:
        if r:
            print(f"  {r['layout']:8s} gain {r['gain']:.2f}  lag {r['lag'] * 1000:4.0f} ms  max err {r['max_err']:.3f} rad"
                  f"  |tau| {r['tau_max']:.1f} Nm")


if __name__ == "__main__":
    main()
