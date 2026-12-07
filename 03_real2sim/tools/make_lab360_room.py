"""The lab around the desk for MuJoCo's own viewer: a room-sized box with the splat's panorama projected on it.

MuJoCo's viewer cannot draw the Gaussian splat. A skybox (make_lab360_skybox.py) looks right only from one
point: it is infinitely far away, so zooming out leaves the robot tiny in front of a huge room. Here the same
panorama is put on geometry of the real room's size instead - floor at z = 0, the four walls and the ceiling
where the splat has them - each point coloured with what the panorama sees in its direction from where it was
rendered. Floor and walls then stay where they belong from every viewpoint and zoom; only things standing in
the room (chairs, desks) look painted onto the floor and walls.

    python 03_real2sim/tools/make_lab360_room.py      # lab_assets/viewer/lab360_room360.obj + .png

The room bounds come from the splat (98th percentiles of its points; see --bounds). lab_scene.py uses it for
--viewer-room room360 (the default when the files exist).
"""

import argparse
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (ROOT,):
    if p not in sys.path:
        sys.path.insert(0, p)
import lab_assets  # noqa: E402

OUT_MESH = lab_assets.viewer("lab360_room360.obj")
OUT_TEX = lab_assets.viewer("lab360_room360.png")
# cube faces: forward, up (world frame)
CUBE = {"+x": ([1, 0, 0], [0, 0, 1]), "-x": ([-1, 0, 0], [0, 0, 1]), "+y": ([0, 1, 0], [0, 0, 1]),
        "-y": ([0, -1, 0], [0, 0, 1]), "+z": ([0, 0, 1], [-1, 0, 0]), "-z": ([0, 0, -1], [1, 0, 0])}


def render_cube(bg, center, size):
    faces = {}
    for name, (f, u) in CUBE.items():
        f, u = np.array(f, float), np.array(u, float)
        r = np.cross(f, u)
        col, alpha = bg.renderer.render(center, np.stack([r, u, -f], axis=1), 90.0, size, size)
        faces[name] = (np.clip(col + (1 - alpha[..., None]) * 0.55, 0, 1), f, u, r)
    return faces


def equirect(faces, size, width):
    """Equirectangular panorama (width x width/2), row 0 = straight up, column 0 = longitude -180 deg."""
    h = width // 2
    lon = (np.arange(width) + 0.5) / width * 2 * np.pi - np.pi
    lat = np.pi / 2 - (np.arange(h) + 0.5) / h * np.pi
    lon, lat = np.meshgrid(lon, lat)
    d = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1)
    out = np.zeros((h, width, 3), np.float32)
    best = np.full((h, width), -np.inf)
    for name, (img, f, u, r) in faces.items():
        df = d @ f
        use = (df > best) & (df > 0)
        best = np.where(use, df, best)
        x = (d @ r) / np.maximum(df, 1e-6)
        y = (d @ u) / np.maximum(df, 1e-6)
        mx = ((x + 1) / 2 * size - 0.5).astype(np.float32)
        my = ((1 - y) / 2 * size - 0.5).astype(np.float32)
        s = cv2.remap(img.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        out[use] = s[use]
    return out


def room_mesh(lo, hi, center, n):
    """Inside-facing box from lo to hi, each face n x n quads, separate vertices per triangle, with
    equirectangular uv as seen from `center`."""
    tris = []
    for axis in range(3):
        for side in (0, 1):
            a, b = [k for k in range(3) if k != axis]
            g = np.linspace(0, 1, n + 1)
            for i in range(n):
                for j in range(n):
                    quad = []
                    for di, dj in ((0, 0), (1, 0), (1, 1), (0, 1)):
                        p = np.zeros(3)
                        p[axis] = hi[axis] if side else lo[axis]
                        p[a] = lo[a] + (hi[a] - lo[a]) * g[i + di]
                        p[b] = lo[b] + (hi[b] - lo[b]) * g[j + dj]
                        quad.append(p)
                    # winding so the triangles face the inside of the box
                    nrm = np.cross(quad[1] - quad[0], quad[2] - quad[0])
                    inward = (-1 if side else 1)
                    if np.sign(nrm[axis]) != inward:
                        quad = quad[::-1]
                    tris += [(quad[0], quad[1], quad[2]), (quad[0], quad[2], quad[3])]
    tris = np.array(tris)                                         # (T, 3, 3)
    d = tris - center
    lon = np.arctan2(d[..., 1], d[..., 0])
    lat = np.arctan2(d[..., 2], np.hypot(d[..., 0], d[..., 1]))
    u = (lon + np.pi) / (2 * np.pi)
    v = (lat + np.pi / 2) / np.pi                                 # OBJ: v = 1 at the top of the image
    span = u.max(1) - u.min(1)                                    # triangles across the -180 / 180 deg seam
    wrap = span > 0.5
    u[wrap] = np.where(u[wrap] < 0.5, u[wrap] + 1.0, u[wrap])
    return tris, np.stack([u, v], -1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--center", type=float, nargs=3, default=[0.3, 0.1, 1.2], help="m, panorama point")
    p.add_argument("--bounds", type=float, nargs=6, default=None, help="x0 y0 z0 x1 y1 z1 (default: from the splat)")
    p.add_argument("--face", type=int, default=1536, help="px per cube face rendered from the splat")
    p.add_argument("--width", type=int, default=4096, help="panorama texture width (height = width / 2)")
    p.add_argument("--n", type=int, default=48, help="quads per room face side")
    p.add_argument("--quality", default="full", choices=["light", "full"])
    a = p.parse_args()
    import mujoco
    from splat.background import SplatBackground
    from splat.renderer import load_ply, transform_splats
    m = mujoco.MjModel.from_xml_string("<mujoco><worldbody/></mujoco>")
    if a.bounds:
        lo, hi = np.array(a.bounds[:3]), np.array(a.bounds[3:])
    else:
        from splat.background import ALIGN_JSON
        cfg = json.load(open(ALIGN_JSON))
        s = load_ply(lab_assets.splat_ply(a.quality))
        x = transform_splats(s, np.array(cfg["to_world"]))["xyz"][s["opacity"] > 0.5]
        lo, hi = np.percentile(x, 1.5, axis=0), np.percentile(x, 98.5, axis=0)
        lo[2] = 0.0
    center = np.array(a.center, float)
    print(f"room box {np.round(lo, 2)} .. {np.round(hi, 2)} m, panorama from {center}")
    bg = SplatBackground(m, quality=a.quality, env_prefix="env/")
    pano = equirect(render_cube(bg, center, a.face), a.face, a.width)
    os.makedirs(os.path.dirname(OUT_TEX), exist_ok=True)
    cv2.imwrite(OUT_TEX, cv2.cvtColor((pano * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
    tris, uv = room_mesh(lo, hi, center, a.n)
    with open(OUT_MESH, "w") as f:
        f.write(f"# lab360 room box with the splat panorama projected from {center.tolist()} (make_lab360_room.py)\n")
        f.write("".join("v %.4f %.4f %.4f\n" % tuple(p) for p in tris.reshape(-1, 3)))
        f.write("".join("vt %.6f %.6f\n" % tuple(t) for t in uv.reshape(-1, 2)))
        f.write("".join(f"f {3*k+1}/{3*k+1} {3*k+2}/{3*k+2} {3*k+3}/{3*k+3}\n" for k in range(len(tris))))
    print(f"wrote {OUT_TEX} ({a.width}x{a.width // 2}) and {OUT_MESH} ({len(tris)} triangles)")
    json.dump(dict(lo=lo.round(3).tolist(), hi=hi.round(3).tolist(), center=center.tolist()),
              open(os.path.splitext(OUT_MESH)[0] + ".json", "w"))


if __name__ == "__main__":
    main()
