"""Pick-and-places prepared in advance, for watching the scripted policy in the live simulator without waits.

Planning one scene takes 5-20 s (most random box positions have no safe plan, and it competes with the
simulator for the CPU), and a plan can still fail in the physics. This builds a library on the offline simulator
(physics only): it draws scenes, plans them, runs each plan in the physics, and keeps those that succeed - the
scene's seed, the start pose and the joint waypoints. box_into_box (live, without --root) then asks the simulator
for a library scene by its seed and plays the stored waypoints: the robot starts moving at once.

    python -m g1lab.scripted.demo_library --count 30          # -> 04_recording/g1lab/scripted/demo_library.json
    python -m g1lab.scripted.demo_library --count 30 --append # add more

The simulator must run with the same box size (--wrap-scale, stored in the file; default 1.08 1.06 1.07).
"""

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
LIBRARY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "demo_library.json")


def load(path=LIBRARY):
    return json.load(open(path)) if os.path.exists(path) else None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--count", type=int, default=30)
    p.add_argument("--wrap-scale", type=float, nargs=3, default=[1.08, 1.06, 1.07])
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out", default=LIBRARY)
    p.add_argument("--append", action="store_true")
    a = p.parse_args()
    from g1lab.scripted import box_into_box as B
    from g1lab.scripted.offline import OfflineRobot
    from g1lab.scripted.sim_model import SimModel
    lib = load(a.out) if a.append else None
    if lib and lib["wrap_scale"] != a.wrap_scale:
        sys.exit(f"{a.out} was made for --wrap-scale {lib['wrap_scale']}")
    lib = lib or dict(wrap_scale=a.wrap_scale, entries=[])
    robot = OfflineRobot(a.wrap_scale, seed=a.seed)
    robot.reset_sim()
    st = robot.sim_state()
    model = SimModel(np.array(st["wrapped_box"]["half"]) / B.WRAP_COL_HALF)
    rng = np.random.default_rng(a.seed + len(lib["entries"]))
    t0, tried = time.time(), 0
    while len(lib["entries"]) < a.count:
        tried += 1
        home = B.plan_home(model, rng)
        B.go_to(robot, model, home)
        req = {"seed": int(rng.integers(1 << 30))}
        robot.reset_sim(json.dumps(req))
        st = robot.sim_state()
        prm = B.sample_params(rng)
        try:
            steps, info = B.plan_episode(model, st, home, prm, rng)
        except B.PlanError:
            continue
        snap = robot.snapshot()
        ep, info = B.execute(robot, None, model, prm, steps, info)
        B.settle(robot)
        verdict = ep.verdict(robot.success())
        robot.restore(snap)
        if verdict != "success":
            print(f"[library] scene {req['seed']}: {verdict}", flush=True)
            continue
        lib["entries"].append(dict(
            request=req, home=np.round(home, 6).tolist(), params={k: float(v) for k, v in prm.items()},
            steps=[[n, np.round(q, 6).tolist(), ph] for n, q, ph in steps],
            box=dict(center=st["wrapped_box"]["center"], quat=st["wrapped_box"]["quat"]),
            info={k: v for k, v in info.items() if isinstance(v, (int, float, str, list, tuple))}))
        json.dump(lib, open(a.out, "w"))
        print(f"[library] {len(lib['entries'])}/{a.count} kept ({tried} scenes tried, {time.time() - t0:.0f} s)",
              flush=True)
    print(f"[library] wrote {a.out}")
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
