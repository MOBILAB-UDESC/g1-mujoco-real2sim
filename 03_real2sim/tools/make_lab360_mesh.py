"""The lab360 reconstruction mesh, placed in the sim's world, for MuJoCo's own viewer window.

MuJoCo's viewer cannot draw the Gaussian splat; it can draw the textured mesh the same capture produced
(lab_assets/capture/lab_background_200000.obj, or $LAB360/...; 200k faces, one 4096 px texture). This moves it with the splat's
alignment (lab_assets/splat/splat_align.json: scale, yaw, offset), drops the faces around the desk and the robot (the
sim draws those itself; the same crop boxes as the splat) and writes it next to the other lab meshes:

    python 03_real2sim/tools/make_lab360_mesh.py          # lab_assets/viewer/lab360_room.obj + .png

lab_scene.py adds it (visual only, geom group 4) when the files exist; the viewer shows group 4, the robot's
cameras do not (they get the splat itself).
"""

import argparse
import json
import os
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import lab_assets  # noqa: E402

SRC = os.path.join(lab_assets.CAPTURE_DIR, "lab_background_200000.obj")
OUT_MESH = lab_assets.viewer("lab360_room.obj")
OUT_TEX = lab_assets.viewer("lab360_room.png")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", default=SRC)
    p.add_argument("--align", default=lab_assets.SPLAT_ALIGN)
    a = p.parse_args()
    cfg = json.load(open(a.align))
    T = np.array(cfg["to_world"], float)
    A, t = T[:3, :3], T[:3, 3]
    R = A / np.cbrt(np.linalg.det(A))
    v, vt, vn, faces, tex = [], [], [], [], None
    with open(a.src) as f:
        for line in f:
            if line.startswith("v "):
                v.append(line.split()[1:4])
            elif line.startswith("vt "):
                vt.append(line.split()[1:3])
            elif line.startswith("vn "):
                vn.append(line.split()[1:4])
            elif line.startswith("f "):
                faces.append([c.split("/") for c in line.split()[1:4]])
    v = np.array(v, float) @ A.T + t
    vn = np.array(vn, float) @ R.T if vn else None
    fv = np.array([[int(c[0]) - 1 for c in face] for face in faces])
    # faces with any corner inside a crop box (desk + boxes, robot + gantry) are dropped
    drop = np.zeros(len(fv), bool)
    for b in cfg.get("crop", []):
        c, h, yaw = np.array(b["center"]), np.array(b["half"]), float(b.get("yaw", 0.0))
        d = v - c
        cs, sn = np.cos(yaw), np.sin(yaw)
        local = np.stack([cs * d[:, 0] + sn * d[:, 1], -sn * d[:, 0] + cs * d[:, 1], d[:, 2]], 1)
        inside = np.all(np.abs(local) <= h, axis=1)
        drop |= inside[fv].any(axis=1)
    keep = [faces[i] for i in np.flatnonzero(~drop)]
    os.makedirs(os.path.dirname(OUT_MESH), exist_ok=True)
    with open(OUT_MESH, "w") as f:
        f.write("# lab360 reconstruction mesh in the sim's world frame (03_real2sim/tools/make_lab360_mesh.py)\n")
        f.write("".join("v %.5f %.5f %.5f\n" % tuple(x) for x in v))
        f.write("".join(f"vt {u} {w}\n" for u, w in vt))
        if vn is not None:
            f.write("".join("vn %.4f %.4f %.4f\n" % tuple(x) for x in vn))
        f.write("".join("f " + " ".join("/".join(c) for c in face) + "\n" for face in keep))
    tex = os.path.splitext(a.src)[0] + ".png"
    shutil.copyfile(tex, OUT_TEX)
    print(f"wrote {OUT_MESH}: {len(keep)} of {len(faces)} faces ({drop.sum()} around the desk / robot dropped), "
          f"extent {np.round(v.min(0), 1)} .. {np.round(v.max(0), 1)} m; texture {OUT_TEX}")


if __name__ == "__main__":
    sys.exit(main())
