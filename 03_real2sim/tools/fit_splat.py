"""Place the lab360 Gaussian splat in the sim's world frame: scale, yaw, offset, and what to cut out of it.

The capture (lab_assets/splat/*.ply; ours: Spirula / COLMAP) is levelled (z up) but has no metric scale and
an arbitrary origin. The robot's work cell is in it: the blue desk with the cardboard box and the wrapped box,
and the G1 on its gantry. This finds the blue desk top and the cardboard box rim in the splat and maps them
onto the sim's desk and cardboard box (scene_lab.xml):

  * scale  from the desk top's size (1.25 x 0.45 m) and the cardboard box's (0.49 x 0.33 m), averaged;
  * yaw    from the desk's long side (sim y); the robot is on the desk's -x side;
  * offset the desk top's centre -> (0.445, 0.165, 0.74).
The result is checked against the cardboard box, which must land near (0.44, 0.415).

Cut out of the splat (they are in the sim already, and would otherwise be drawn twice): the desk with both
boxes, and the robot with its gantry. The floor under them stays.

    python 03_real2sim/tools/fit_splat.py                    # writes lab_assets/splat/splat_align.json
    python 03_real2sim/tools/fit_splat.py --seed-xy 0.40 -0.24   # where to look for the desk (raw splat units)
"""

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import lab_assets  # noqa: E402
from splat.renderer import load_ply  # noqa: E402

PLY = lab_assets.splat_ply("full") if os.path.exists(lab_assets.splat_ply("full")) else lab_assets.splat_ply("light")
OUT = lab_assets.SPLAT_ALIGN

DESK_TOP = np.array([0.445, 0.165, 0.74])     # sim: desk body pos + top of desk_top_col
DESK_SIZE = np.array([1.25, 0.45])            # long (sim y), short (sim x)
CARD_CENTRE = np.array([0.44, 0.415])
CARD_SIZE = np.array([0.49, 0.33])
CARD_H = 0.18

# Regions removed from the splat (sim world frame): desk + boxes, robot + gantry. z starts above the floor.
CROP = [
    dict(name="desk_and_boxes", center=[0.445, 0.165, 0.60], half=[0.32, 0.72, 0.58], yaw=0.0),
    dict(name="robot_and_gantry", center=[-0.10, 0.0, 1.35], half=[0.42, 0.48, 1.33], yaw=0.0),
]


def fit_rect(p, angle_guess_deg, span=15.0):
    """Smallest 2-98 % rectangle around 2D points: (angle rad of its first axis, sizes (a, b), centre)."""
    best = None
    for ang in np.radians(np.arange(angle_guess_deg - span, angle_guess_deg + span, 0.25)):
        u = np.array([np.cos(ang), np.sin(ang)])
        v = np.array([-u[1], u[0]])
        qa, qb = np.percentile(p @ u, [2, 98]), np.percentile(p @ v, [2, 98])
        area = np.ptp(qa) * np.ptp(qb)
        if best is None or area < best[0]:
            best = (area, ang, qa, qb, u, v)
    _, ang, qa, qb, u, v = best
    return ang, np.array([np.ptp(qa), np.ptp(qb)]), u * qa.mean() + v * qb.mean()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ply", default=PLY)
    p.add_argument("--seed-xy", type=float, nargs=2, default=[0.40, -0.24],
                   help="desk centre, roughly, in raw splat units (top-down views: tools in this script's docs)")
    p.add_argument("--out", default=OUT)
    a = p.parse_args()
    s = load_ply(a.ply)
    x, rgb, op = s["xyz"], s["rgb"], s["opacity"]
    r, g, b = rgb.T
    seed = np.array(a.seed_xy)
    near = np.hypot(*(x[:, :2] - seed).T) < 0.2
    # floor: the lowest dense layer near the desk
    h, e = np.histogram(x[near, 2], bins=np.arange(x[near, 2].min(), x[near, 2].max(), 0.002), weights=op[near])
    floor = float(e[np.argmax(h[: len(h) // 2])] + 0.001)
    # desk top: the dominant height of blue splats
    blue = near & (b > r + 0.12) & (b > g + 0.05) & (op > 0.3)
    h, e = np.histogram(x[blue, 2], bins=np.arange(floor, floor + 0.4, 0.002))
    desk_z = float(e[np.argmax(h)] + 0.001)
    top = blue & (np.abs(x[:, 2] - desk_z) < 0.006)
    # coarse long-axis direction: PCA of the desk-top splats
    pts = x[top, :2]
    w, v = np.linalg.eigh(np.cov((pts - pts.mean(0)).T))
    guess = np.degrees(np.arctan2(v[1, 1], v[0, 1]))
    ang_desk, size_desk, c_desk = fit_rect(pts, guess)
    if size_desk[0] < size_desk[1]:
        ang_desk += np.pi / 2
        size_desk = size_desk[::-1]
    # cardboard box rim: brown splats a little above the desk
    # ... inside the desk's footprint only (the workbench behind it has an orange top)
    ua = np.array([np.cos(ang_desk), np.sin(ang_desk)])
    d = x[:, :2] - c_desk
    on_desk = (np.abs(d @ ua) < 0.45 * size_desk[0]) & (np.abs(d @ [-ua[1], ua[0]]) < 0.45 * size_desk[1])
    rough = DESK_SIZE[0] / size_desk[0]
    brown = on_desk & (r > b + 0.1) & (r > g) & (op > 0.3) & (x[:, 2] > desk_z + 0.10 / rough) \
        & (x[:, 2] < desk_z + 0.25 / rough)
    ang_card, size_card, c_card = fit_rect(x[brown, :2], np.degrees(ang_desk))
    if size_card[0] < size_card[1]:
        size_card = size_card[::-1]
    rim_z = float(np.median(x[brown, 2]))
    scales = dict(desk_long=DESK_SIZE[0] / size_desk[0], desk_short=DESK_SIZE[1] / size_desk[1],
                  card_long=CARD_SIZE[0] / size_card[0], card_short=CARD_SIZE[1] / size_card[1],
                  desk_height=DESK_TOP[2] / (desk_z - floor), card_height=CARD_H / (rim_z - desk_z))
    scale = float(np.mean([scales[k] for k in ("desk_long", "desk_short", "card_long", "card_short")]))
    # sim y = the desk's long axis; pick its sign so the cardboard box (sim +y of the desk) is on +y
    u = np.array([np.cos(ang_desk), np.sin(ang_desk)])
    if (c_card - c_desk) @ u < 0:
        u = -u
    yaw = float(np.pi / 2 - np.arctan2(u[1], u[0]))      # rotate raw -> sim so that u -> +y
    cs, sn = np.cos(yaw), np.sin(yaw)
    R = np.array([[cs, -sn, 0], [sn, cs, 0], [0, 0, 1]])
    t = DESK_TOP - scale * R @ np.array([c_desk[0], c_desk[1], desk_z])
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = scale * R, t
    card_sim = (T @ [c_card[0], c_card[1], rim_z, 1])[:3]
    floor_sim = float((T @ [0, 0, floor, 1])[2])
    print(f"floor {floor:.4f}, desk top {desk_z:.4f}, cardboard rim {rim_z:.4f} (raw units)")
    print("scale estimates: " + ", ".join(f"{k} {v:.3f}" for k, v in scales.items()) + f" -> {scale:.3f}")
    print(f"yaw {np.degrees(yaw):.2f} deg; cardboard box lands at {card_sim.round(3)} (sim: {CARD_CENTRE}, rim "
          f"{DESK_TOP[2] + CARD_H:.2f}); floor at z = {floor_sim:.3f}")
    err = float(np.linalg.norm(card_sim[:2] - CARD_CENTRE))
    if err > 0.05:
        sys.exit(f"cardboard box {err * 100:.0f} cm from where the sim has it: wrong desk? try --seed-xy")
    out = dict(ply=os.path.basename(a.ply),
               to_world=T.round(6).tolist(), scale=scale, yaw_deg=float(np.degrees(yaw)), floor_z=floor_sim,
               crop=CROP, check=dict(cardboard_box_xy=card_sim[:2].round(4).tolist(), error_m=round(err, 4)),
               light_gain=1.0)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=2)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
