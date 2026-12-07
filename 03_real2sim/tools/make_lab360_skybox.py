"""A 360-degree panorama of the lab360 Gaussian splat as MuJoCo's skybox, for MuJoCo's own viewer window.

Renders the six cube faces (90 deg each) from the splat, seen from above the desk, and writes them where
lab_scene.py looks for them (lab_assets/viewer/lab360_sky_{right,left,up,down,front,back}.png). The faces use
MuJoCo's own free-camera orientation for each direction and the inverse of the flips MuJoCo applies to skybox
faces (measured with a labelled test cube: the four sides are mirrored left-right, "up" is transposed, "down"
anti-transposed), so the panorama lines up with the scene.

    python 03_real2sim/tools/make_lab360_skybox.py [--size 1024] [--center 0.3 0.1 1.2]

The splat's desk, boxes and robot are cut out (lab_assets/splat/splat_align.json), so they are not in the panorama.
A skybox is infinitely far away: it does not shift with depth when the view moves; far walls look right,
near things (chairs, the workbench) slide a little against the floor when you orbit.
"""

import argparse
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REPO = os.path.dirname(ROOT)
for p in (ROOT, os.path.join(REPO, "01_teleop", "g1sim"), os.path.join(REPO, "02_wrist_cameras")):
    if p not in sys.path:
        sys.path.insert(0, p)
import lab_assets  # noqa: E402

TEX = lab_assets.VIEWER_DIR
# face name -> (MuJoCo free camera azimuth, elevation) that looks at it, image fix-up
FACES = {
    "right": (0, 0, "hflip"), "left": (180, 0, "hflip"), "back": (90, 0, "hflip"), "front": (270, 0, "hflip"),
    "up": (0, 89.9, "transpose"), "down": (0, -89.9, "antitranspose"),
}


def fix(img, how):
    if how == "hflip":
        return img[:, ::-1]
    if how == "transpose":
        return np.transpose(img, (1, 0, 2))
    if how == "antitranspose":
        return np.transpose(img, (1, 0, 2))[::-1, ::-1]
    return img


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--size", type=int, default=1024)
    p.add_argument("--center", type=float, nargs=3, default=[0.3, 0.1, 1.2], help="m, where the panorama is seen from")
    p.add_argument("--quality", default="full", choices=["light", "full"])
    a = p.parse_args()
    import mujoco
    from splat.background import SplatBackground
    m = mujoco.MjModel.from_xml_string(
        f'<mujoco><visual><global offwidth="{a.size}" offheight="{a.size}" fovy="90"/></visual><worldbody/></mujoco>')
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    r = mujoco.Renderer(m, a.size, a.size)
    bg = SplatBackground(m, quality=a.quality, env_prefix="env/")
    for name, (az, el, how) in FACES.items():
        vc = mujoco.MjvCamera()
        vc.lookat[:], vc.distance, vc.azimuth, vc.elevation = a.center, 1e-3, az, el
        r.update_scene(d, camera=vc)
        glc = r.scene.camera[0]
        fwd, up = np.array(glc.forward, float), np.array(glc.up, float)
        mat = np.stack([np.cross(fwd, up), up, -fwd], axis=1)
        col, alpha = bg.renderer.render(np.array(a.center, float), mat, 90.0, a.size, a.size)
        grey = np.full(3, 0.55, np.float32)                   # where the splat has nothing: neutral grey
        rgb = np.clip(col + (1 - alpha[..., None]) * grey, 0, 1)
        os.makedirs(TEX, exist_ok=True)
        out = os.path.join(TEX, f"lab360_sky_{name}.png")
        cv2.imwrite(out, cv2.cvtColor((fix(rgb, how) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
        print(f"wrote {out} (coverage {100 * alpha.mean():.0f} %)")


if __name__ == "__main__":
    main()
