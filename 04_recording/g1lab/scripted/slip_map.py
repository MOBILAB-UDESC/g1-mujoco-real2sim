"""Does the box slip in the hands? A map over hand-box friction and where along the box the hands grip.

Physics only (offline simulator, no images). One fixed, easy scene (box upright, in the middle of the
reachable area); for each friction and grip position (slide_x: palm centre along the box, 0 = its middle,
negative = toward the robot) the scripted cycle runs once and reports how far the box moved / turned in the
hands while carried, and whether it ended in the cardboard box.

    python -m g1lab.scripted.slip_map --png docs/media/v3/slip_map.png
"""

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

SCENE = dict(seed=5, flip=0, face=0, light=1)
BOX_XY = (0.36, -0.18)      # box centre (robot frame): reachable in calib/reach_map.json, facing the robot


def place(robot, xy):
    """Desk and cardboard box at their nominal poses, the wrapped box upright at xy facing the robot."""
    import mujoco
    s = robot.s
    t, m, d = s.task, s.model, s.data
    m.body_pos[t.desk], m.body_quat[t.desk] = t.desk_pos0, [1, 0, 0, 0]
    m.body_pos[t.box], m.body_quat[t.box] = t.box_pos0, [1, 0, 0, 0]
    qa, va = t._free_qpos(t.wrap)
    yaw = np.arctan2(xy[1], xy[0])
    d.qpos[qa:qa + 3] = [xy[0], xy[1], t.wrap_pos0[2]]
    d.qpos[qa + 3:qa + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    d.qvel[va:va + 6] = 0
    mujoco.mj_forward(m, d)
    for _ in range(20):
        robot.tick()


def run(args):
    friction, slide, press, grip_mode = args
    from g1lab.scripted import box_into_box as B
    from g1lab.scripted.offline import OfflineRobot
    from g1lab.scripted.sim_model import SimModel
    robot = OfflineRobot((1.08, 1.06, 1.07), seed=1, extra_args=["--grip", grip_mode])
    want = dict(SCENE, grip=dict(friction=friction, mass=1.1))
    robot.reset_sim(json.dumps(want))
    place(robot, BOX_XY)
    st = robot.sim_state()
    model = SimModel(np.array(st["wrapped_box"]["half"]) / B.WRAP_COL_HALF)
    rng = np.random.default_rng(0)
    home = B.plan_home(model)
    p = dict(press=press, grasp_dz=-0.015, slide_x=slide, toe_in=np.radians(3.5), side=0.06, lift_extra=0.095,
             jitter=0.0, speed=0.9)
    old = B.SLIDE_FALLBACK
    B.SLIDE_FALLBACK = ()                      # exactly this grip, or nothing
    try:
        steps, info = B.plan_episode(model, st, home, p, rng)
    except B.PlanError as err:
        return dict(friction=friction, slide=slide, press=press, plan=False, why=str(err))
    finally:
        B.SLIDE_FALLBACK = old
    B.go_to(robot, model, home)
    ep, info = B.execute(robot, None, model, p, steps, info)
    B.settle(robot)
    return dict(friction=friction, slide=slide, press=press, plan=True, verdict=ep.verdict(robot.success()),
                slip_cm=round(ep.max_slip * 100, 2), tilt_deg=round(ep.max_tilt, 1), in_box=robot.success())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--frictions", type=float, nargs="+", default=[0.35, 0.45, 0.6, 0.75, 0.9, 1.5])
    p.add_argument("--slides", type=float, nargs="+", default=[-0.075, -0.06, -0.045, -0.03, -0.015, 0.0, 0.015])
    p.add_argument("--press", type=float, default=0.042)
    p.add_argument("--grip", default="slip")
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--out", default=None)
    p.add_argument("--png", default=None)
    a = p.parse_args()
    jobs = [(f, s, a.press, a.grip) for f in a.frictions for s in a.slides]
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(run, jobs))
    for r in res:
        print(json.dumps(r), flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
    if a.png:
        draw(res, a.frictions, a.slides, a.png)
    sys.stdout.flush()
    os._exit(0)


def draw(res, frictions, slides, path, px=70):
    import cv2
    H, W = len(frictions) * px, len(slides) * px
    img = np.full((H + 60, W + 90, 3), 255, np.uint8)
    for r in res:
        i, j = frictions.index(r["friction"]), slides.index(r["slide"])
        y0, x0 = H - (i + 1) * px, 90 + j * px
        if not r["plan"]:
            col, txt = (200, 200, 200), "no plan"
        else:
            bad = r["verdict"] != "success"
            col = (90, 90, 230) if bad else (120, 200, 120)
            txt = f"{r['slip_cm']:.1f}cm {r['tilt_deg']:.0f}d"
        cv2.rectangle(img, (x0, y0), (x0 + px - 2, y0 + px - 2), col, -1)
        cv2.putText(img, txt, (x0 + 3, y0 + px // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (0, 0, 0), 1)
    for i, f in enumerate(frictions):
        cv2.putText(img, f"mu {f:.2f}", (4, H - i * px - px // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
    for j, s in enumerate(slides):
        cv2.putText(img, f"{100 * s:+.1f}", (90 + j * px + 10, H + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
    cv2.putText(img, "grip along the box [cm from its middle, - = toward the robot]  green = held, red = dropped/slipped",
                (4, H + 45), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 1)
    cv2.imwrite(path, img)


if __name__ == "__main__":
    main()
