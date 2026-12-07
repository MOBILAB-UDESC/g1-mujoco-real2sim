"""Where on the desk can the scripted grasp take the wrapped box? A map, from the planner itself.

For a grid of box positions on the (nominal) desk, a few box yaws and both box orientations, it runs the
planner of box_into_box.py with mid-range motion parameters (its own fallbacks included) and records whether a
plan exists and which grip / lift it used. No physics: physics success is measured by the offline sweeps.

    python -m g1lab.scripted.reach_map --out 03_real2sim/calib/reach_map.json --png docs/media/v3/reach_map.png

lab_scene.place_objects reads calib/reach_map.json (when present) to keep sampled boxes where plans exist.
"""

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

WRAP_SCALE = (1.08, 1.06, 1.07)
_model = _home = _task = None


def mid_params():
    return dict(press=0.042, grasp_dz=-0.015, slide_x=-0.01, toe_in=np.radians(3.5), side=0.06, lift_extra=0.095,
                jitter=0.0, speed=0.9)


def _init():
    global _model, _home, _task
    from g1lab.scripted import box_into_box as B
    from g1lab.scripted.sim_model import SimModel
    import lab_scene as L
    _model = SimModel(WRAP_SCALE)
    _task = L.LabTask(_model.m, "env/")
    _home = B.plan_home(_model)


def state_for(task, x, y, yaw, flip):
    """rt/sim_state with the desk and cardboard box at their nominal poses and the box centred at (x, y)."""
    import lab_scene as L
    up = task.wrap_half[2]
    z0 = task.wrap_pos0[2]
    pos = np.array([x, y, z0 + (2 * up if flip else 0.0)])
    return {"desk": {"pos": task.desk_pos0.tolist(), "quat": [1, 0, 0, 0]},
            "cardboard_box": {"pos": task.box_pos0.tolist(), "quat": [1, 0, 0, 0]},
            "wrapped_box": {"pos": pos.tolist(), "quat": L._quat_yaw(yaw, flip),
                            "center": [x, y, z0 + up], "half": task.wrap_half.tolist()}}


def plan_at(args):
    x, y, yaw_deg, flip = args
    from g1lab.scripted import box_into_box as B
    if _model is None:
        _init()
    st = state_for(_task, x, y, np.arctan2(y, x) + np.radians(yaw_deg), flip)   # yaw relative to facing the robot
    rng = np.random.default_rng(0)
    try:
        _, info = B.plan_episode(_model, st, _home, mid_params(), rng)
        return dict(x=x, y=y, yaw=yaw_deg, flip=flip, ok=True, slide=info["slide"], lift_cm=info["lift_cm"],
                    lowered_cm=info["lowered_cm"], transit_cm=info["transit_cm"])
    except B.PlanError as err:
        return dict(x=x, y=y, yaw=yaw_deg, flip=flip, ok=False, why=str(err).split(":")[0])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--x", type=float, nargs=3, default=[0.28, 0.56, 0.02], help="box centre x: from to step")
    p.add_argument("--y", type=float, nargs=3, default=[-0.42, 0.04, 0.02], help="box centre y: from to step")
    p.add_argument("--yaws", type=float, nargs="+", default=[-20.0, 0.0, 20.0])
    p.add_argument("--flips", type=int, nargs="+", default=[0, 1])
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    p.add_argument("--out", default=None)
    p.add_argument("--png", default=None)
    a = p.parse_args()
    xs = np.round(np.arange(a.x[0], a.x[1] + 1e-9, a.x[2]), 3)
    ys = np.round(np.arange(a.y[0], a.y[1] + 1e-9, a.y[2]), 3)
    jobs = [(float(x), float(y), yw, fl) for x in xs for y in ys for yw in a.yaws for fl in a.flips]
    print(f"{len(jobs)} plans on {a.workers} processes", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(plan_at, jobs, chunksize=4))
    ok = sum(r["ok"] for r in res)
    print(f"plans found: {ok} of {len(res)}")
    from collections import Counter
    print("failures by step:", dict(Counter(r.get("why") for r in res if not r["ok"])))
    out = dict(wrap_scale=WRAP_SCALE, xs=xs.tolist(), ys=ys.tolist(), yaws=a.yaws, flips=a.flips, results=res)
    if a.out:
        json.dump(out, open(a.out, "w"))
        print(f"wrote {a.out}")
    if a.png:
        draw(out, a.png)
    sys.stdout.flush()
    os._exit(0)


def draw(out, path, px=18):
    """Top view (robot at the bottom, +x up): share of yaw/flip variants with a plan, per grid cell."""
    import cv2
    xs, ys = np.array(out["xs"]), np.array(out["ys"])
    share = np.zeros((len(xs), len(ys)))
    n = np.zeros_like(share)
    for r in out["results"]:
        i, j = int(np.argmin(np.abs(xs - r["x"]))), int(np.argmin(np.abs(ys - r["y"])))
        share[i, j] += r["ok"]
        n[i, j] += 1
    share /= np.maximum(n, 1)
    H, W = len(xs) * px, len(ys) * px
    img = np.full((H + 40, W + 60, 3), 255, np.uint8)
    for i in range(len(xs)):
        for j in range(len(ys)):
            v = share[i, j]
            col = (int(235 * (1 - v)), int(235 - 60 * v), int(235 * (1 - v)))   # grey (none) -> green (all)
            y0 = H - (i + 1) * px
            x0 = W - (j + 1) * px          # +y (robot's left) to the left of the picture
            cv2.rectangle(img, (x0, y0), (x0 + px - 1, y0 + px - 1), col, -1)
    for i in range(0, len(xs), 3):
        cv2.putText(img, f"x {xs[i]:.2f}", (W + 4, H - i * px - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 0), 1)
    for j in range(0, len(ys), 4):
        cv2.putText(img, f"{ys[j]:.2f}", (W - (j + 1) * px, H + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 0, 0), 1)
    cv2.putText(img, "box centre y (robot's left <-)", (4, H + 32), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
    cv2.imwrite(path, img)


if __name__ == "__main__":
    main()
