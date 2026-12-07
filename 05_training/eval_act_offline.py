"""Frame-exact closed-loop test of an ACT checkpoint on the offline simulator, filmed to mp4.

The live sim (scripts/run_sim.sh + run_act.py) runs in real time: on a slow PC its cameras fall to a few fps and
the policy acts on images 0.25 s old, which it never saw in training. Here, like the recorder of the datasets
(g1lab.scripted.offline), the physics waits for the policy: every 1/30 s tick the three cameras are rendered
(splat background, camera effects, JPEG) and the policy sees exactly what the recorder saw. The joint targets
are sent with the gravity feed-forward torques the scripted demonstrations used.

Each episode: a new box placement that the scripted planner can solve (drawn like the recordings, unseen seeds),
the arms at a home pose like the demonstrations, then the policy until success (+2 s) or --max-seconds.

--mode eval_g1 drives the arms like the robot does with g1-lerobot's run-policy.sh, i.e. eval_g1.py of the
MOBILAB-UDESC/unitree_lerobot fork (3998c07): the chunk timing of its AsyncChunks with an inference time of
--latency-ticks (a chunk planned from the observation of tick t is ready at t + L and entered at its step L),
its limit_command (--max-vel / --max-lead, run-policy.sh defaults 0.5 rad/s and 0.25 rad), its ramp_to the first
action, and solve_tau's gravity torques (pin.rnea of xr_teleoperate's arm model). --mode ideal: a new chunk every
--replan-every ticks, no inference delay, no limits (what the network can do at best).

    python 05_training/eval_act_offline.py --policy-path outputs/act-v3-backup-100k --episodes 5 \
        --video outputs/eval/act100k.mp4 [--seed 1] [--wrap-scale 1.05 1.05 1.05] [--replan-every 10]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for p in (os.path.join(REPO, "04_recording"), HERE):
    if p not in sys.path:
        sys.path.insert(0, p)
os.chdir(os.path.join(REPO, "04_recording"))       # like record_offline_parts.sh (relative asset paths)

from run_act import LeRobotPolicy, joint_limits  # noqa: E402
from g1lab.scripted.box_into_box import (RATE, WRAP_COL_HALF, find_scene, go_to, plan_home,  # noqa: E402
                                         settle, wait_scene)
from g1lab.scripted.offline import OfflineRobot  # noqa: E402
from g1lab.robot_io import G1Arms  # noqa: E402


def limit_command(target, prev, measured, max_vel, max_lead, frequency):
    """unitree_lerobot fork (3998c07) eval_robot/utils/utils.py limit_command, unchanged."""
    target = np.asarray(target, dtype=float)
    if max_lead > 0:
        target = np.clip(target, measured - max_lead, measured + max_lead)
    if max_vel > 0:
        step = max_vel / frequency
        target = prev + np.clip(target - prev, -step, step)
    return target


class TeleopGravity:
    """arm_ik.solve_tau: pin.rnea of xr_teleoperate's reduced G1 arm model at zero velocity/acceleration."""
    _ik = None
    _ik_solver = G1Arms._ik_solver
    gravity = G1Arms.gravity
from g1lab.scripted.sim_model import SimModel  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--policy-path", required=True)
    p.add_argument("--episodes", type=int, default=5)
    p.add_argument("--max-seconds", type=float, default=60.0)
    p.add_argument("--replan-every", type=int, default=10, help="ticks between new action chunks (chunk = 100)")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--wrap-scale", type=float, nargs=3, default=[1.05, 1.05, 1.05])
    p.add_argument("--background", default="splat", choices=["splat", "room", "mix"])
    p.add_argument("--camera-profile", choices=["v1", "v2"], default="v2",
                   help="cameras the policy was trained with: v2 = head 960x540 + wrists 424x240, calibrated on the "
                        "re-mounted real head camera (v3 dataset); v1 = all 640x480, first calibration (the first sim "
                        "dataset g1_box_into_box_sim_scripted)")
    p.add_argument("--grip", choices=["slip", "firm"], default="slip",
                   help="hand-box friction: slip (v3 recordings) or firm (no slipping, the first sim dataset)")
    p.add_argument("--light", type=int, choices=[0, 1, 2], default=None,
                   help="force the lighting band (0 dim, 1 normal, 2 bright). Runs with the same --seed and any forced "
                        "band get the same box placements, so dim and bright compare scene by scene")
    p.add_argument("--video", required=True, help="mp4 of the third-person camera, every policy frame")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--no-gravity", action="store_true", help="send joint targets only, no gravity torques")
    p.add_argument("--mode", choices=["ideal", "eval_g1"], default="ideal")
    p.add_argument("--latency-ticks", type=int, default=3, help="eval_g1: inference time in 1/30 s ticks")
    p.add_argument("--max-vel", type=float, default=0.5, help="eval_g1: rad/s (run-policy.sh default)")
    p.add_argument("--max-lead", type=float, default=0.25, help="eval_g1: rad (run-policy.sh default)")
    a = p.parse_args()
    a.video = os.path.abspath(os.path.join(REPO, a.video)) if not os.path.isabs(a.video) else a.video
    os.makedirs(os.path.dirname(a.video), exist_ok=True)

    path = a.policy_path if os.path.isabs(a.policy_path) else os.path.join(REPO, a.policy_path)
    policy = LeRobotPolicy(path, device="cpu", threads=a.threads)
    lo, hi = joint_limits(policy.state_dim)
    robot = OfflineRobot(a.wrap_scale, seed=a.seed, images=True, extra_args=["--background", a.background, "--camera-profile", a.camera_profile,
                                     "--grip", a.grip],
                         overview=a.video)
    sizes = {c: (h, w) for c, (h, w, _) in (robot.image_sizes or {}).items()}
    want = {c: tuple(shape[1:]) for c, shape in policy.image_shapes.items()}
    if any(sizes.get(c) != want[c] for c in want):
        sys.exit(f"[eval] camera sizes differ: the policy wants {want}, the sim renders {sizes} - pick the "
                 f"--camera-profile the policy was trained with")
    print(f"[eval] cameras {sizes} = the policy's | profile {a.camera_profile}, grip {a.grip}", flush=True)
    robot.reset_sim()
    st = wait_scene(robot)
    model = SimModel(np.array(st["wrapped_box"]["half"]) / WRAP_COL_HALF)
    teleop = TeleopGravity()
    rng = np.random.default_rng(1_000_003 + a.seed)
    results, t_video = [], 0.0
    for ep in range(a.episodes):
        robot.images_on = False                     # placing the box and going home: not filmed
        home = plan_home(model, rng)
        found = find_scene(model, home, rng, want=None if a.light is None else {"light": a.light},
                           log=lambda *x, **k: None)
        if not found:
            print(f"[eval] ep {ep}: no solvable box placement found, skipped", flush=True)
            continue
        go_to(robot, model, home)
        robot.reset_sim(json.dumps(found[0]))
        settle(robot)
        robot.images_on = True
        policy.reset()
        t0, success_at, n, i = time.time(), None, int(a.max_seconds * RATE), 0

        def send(q):
            if a.no_gravity:
                robot.command(q)
            else:
                robot.command(q, model.gravity(q) if a.mode == "ideal" else teleop.gravity(q[:14]))

        def step_done(i):
            nonlocal success_at
            robot.tick()
            if success_at is None and robot.success():
                success_at = i
            return success_at is not None and i - success_at >= 2 * RATE

        if a.mode == "ideal":
            chunk, k = None, 0
            for i in range(n):
                obs = robot.observe()
                if chunk is None or k >= a.replan_every:
                    chunk, k = np.asarray(policy.chunk(obs["state"], obs["images"])), 0
                q = np.clip(chunk[min(k, len(chunk) - 1)], lo, hi)
                k += 1
                send(q)
                if step_done(i):
                    break
        else:
            obs = robot.observe()
            cur, ci = np.asarray(policy.chunk(obs["state"], obs["images"])), 0      # the first action waits
            cmd = robot.state().astype(float)                                       # ramp_to(first action)
            step = a.max_vel / RATE
            for _ in range(int(20 * RATE)):
                cmd = cmd + np.clip(cur[0] - cmd, -step, step)
                send(cmd)
                robot.tick()
                if np.max(np.abs(cmd - cur[0])) < 1e-9 and np.max(np.abs(robot.state() - cur[0])) < 0.05:
                    break
            prev, pending, tick = None, None, 0
            for i in range(n):
                obs = robot.observe()
                if pending is not None and tick >= pending[2]:          # a finished plan replaces the chunk
                    chunk, t_obs, _ = pending
                    pending = None
                    if tick - t_obs < len(chunk):
                        cur, ci = chunk, tick - t_obs
                if pending is None:                                       # worker idle: plan from this tick
                    pending = (np.asarray(policy.chunk(obs["state"], obs["images"])), tick, tick + a.latency_ticks)
                target = cur[min(ci, len(cur) - 1)]
                ci += 1
                tick += 1
                measured = obs["state"].astype(float)
                prev = measured.copy() if prev is None else prev
                prev = limit_command(target, prev, measured, a.max_vel, a.max_lead, RATE)
                send(prev)
                if step_done(i):
                    break
        ok = success_at is not None
        frames = i + 1
        res = dict(episode=ep, success=ok, seconds=round(frames / RATE, 1), success_at_s=None if not ok else
                   round(success_at / RATE, 1), video_start_s=round(t_video, 1), wall_s=round(time.time() - t0))
        t_video += frames / RATE
        results.append(res)
        print(f"[eval] ep {ep}: {'SUCCESS at %.1f s' % (success_at / RATE) if ok else 'failed'} "
              f"({frames} frames, video from {res['video_start_s']} s, took {res['wall_s']} s)", flush=True)
    robot.close()
    done = sum(r["success"] for r in results)
    print(f"[eval] {done}/{len(results)} successful | video {a.video}", flush=True)
    with open(os.path.splitext(a.video)[0] + ".json", "w") as f:
        json.dump(dict(policy=a.policy_path, args=vars(a), results=results), f, indent=1)


if __name__ == "__main__":
    main()
