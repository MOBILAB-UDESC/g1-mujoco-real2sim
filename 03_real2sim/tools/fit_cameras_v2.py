"""Fit the sim cameras to the real robot's V2 recordings (head camera re-mounted at a new angle, 16:9 streams).

The sim scene for this is the robot (MuJoCo, at each recorded frame's joint angles) over the lab360 splat with
its own desk, cardboard box and room left in (only the robot is cut out of it): what the real cameras see,
apart from the wrapped box, which moves from episode to episode. Each camera's parameters are optimised so
that the rendered image's edges line up with the real frame's (normalised cross-correlation of blurred
gradient magnitudes, over several frames at once):

  head   position in torso_link (3), pitch, yaw, roll, vertical FOV - coarse grid on pitch / FOV, then Powell
  wrists rotation in the wrist yaw link (3, small), vertical FOV - the D405 mounts did not change, the image
         size did (424x240: a 16:9 crop of the sensor)

    python 03_real2sim/tools/fit_cameras_v2.py --root datasets/real_v2     # writes calib/cameras_v2.json
    python 03_real2sim/tools/fit_cameras_v2.py --sheet docs/media/v3/cameras_v2.jpg --no-fit   # only the sheet

Needs: the splat in lab_assets/ with its splat_align.json (tools/fit_splat.py). The V2 dataset records 14 arm joints and no waist: the
frames used are taken with the waist at 0.
"""

import argparse
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REPO = os.path.dirname(ROOT)
for p in (ROOT, HERE, os.path.join(REPO, "01_teleop", "g1sim"), os.path.join(REPO, "02_wrist_cameras")):
    if p not in sys.path:
        sys.path.insert(0, p)
OUT = os.path.join(ROOT, "calib", "cameras_v2.json")
HEAD_URDF_POS = np.array([0.0576235, 0.01753, 0.42987])
CAMS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
SCALE = 0.5            # fit at half resolution


def quat_from_mat(R):
    q = np.zeros(4)
    import mujoco
    mujoco.mju_mat2Quat(q, np.asarray(R, float).flatten())
    return q


def mat_from_quat(q):
    import mujoco
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(q, float))
    return R.reshape(3, 3)


def head_rotation(pitch, yaw, roll):
    """MuJoCo camera frame (columns x right, y up, z back) looking `pitch` deg down, `yaw` deg left, rolled."""
    from lab_scene import look_rotation
    p, y = np.radians(pitch), np.radians(yaw)
    fwd = np.array([np.cos(p) * np.cos(y), np.cos(p) * np.sin(y), -np.sin(p)])
    return look_rotation(fwd, np.array([0.0, 0.0, 1.0]), roll)


def rotvec(v):
    th = np.linalg.norm(v)
    if th < 1e-12:
        return np.eye(3)
    k = np.asarray(v) / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def edges(rgb):
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    g = cv2.GaussianBlur(g, (0, 0), 1.2)
    mag = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    mag = np.minimum(mag, np.percentile(mag, 98))
    mag = cv2.GaussianBlur(mag, (0, 0), 3.0)
    mag -= mag.mean()
    return mag / (np.linalg.norm(mag) + 1e-9)


class Fitter:
    def __init__(self, root, frames, quality="light"):
        import mujoco
        import g1_xr_sim as G
        from real_frames import RealDataset
        from splat.background import SplatBackground
        self.mj = mujoco
        args = G.parse_args(["--scene", "lab", "--no-viewer", "--no-camera", "--camera-profile", "v2",
                             "--background", "room"])
        self.m, _ = G.build_model(args)
        self.d = mujoco.MjData(self.m)
        self.sizes = args.camera_sizes
        self.bg = SplatBackground(self.m, quality=quality, crop_names=["robot_and_gantry"], foreground_env=())
        self.renderers = {}
        ds = RealDataset(root)
        self.frames = []
        for ep, idx in frames:
            if idx >= ds.length(ep):
                continue
            q = ds.state(ep, idx)
            real = {}
            for cam in CAMS:
                w, h = self.sizes[cam]
                img = cv2.resize(ds.frame(cam, ep, idx), (int(w * SCALE), int(h * SCALE)), interpolation=cv2.INTER_AREA)
                real[cam] = (img, edges(img))
            self.frames.append(dict(ep=ep, idx=idx, q=q[:14], real=real))
        self.cid = {c: self.m.camera(c).id for c in CAMS}
        self.pos0 = {c: self.m.cam_pos[self.cid[c]].copy() for c in CAMS}
        self.quat0 = {c: self.m.cam_quat[self.cid[c]].copy() for c in CAMS}
        from wrist_cameras import WRIST_CAM_CALIB     # wrists start from their v1 calibration, not a previous fit
        for side in ("left", "right"):
            c = f"cam_{side}_wrist"
            self.pos0[c] = np.array(WRIST_CAM_CALIB[side]["pos"], float)
            self.quat0[c] = np.array(WRIST_CAM_CALIB[side]["quat"], float)
        self.fovy0 = {c: float(self.m.cam_fovy[self.cid[c]]) for c in CAMS}
        print(f"{len(self.frames)} frames; v1 head fovy {self.fovy0['cam_head']:.1f}, wrist {self.fovy0['cam_left_wrist']:.1f}")

    def renderer(self, cam):
        w, h = self.sizes[cam]
        key = (int(w * SCALE), int(h * SCALE))
        if key not in self.renderers:
            self.renderers[key] = self.mj.Renderer(self.m, key[1], key[0])
        return self.renderers[key]

    def set_cam(self, cam, pos, quat, fovy):
        i = self.cid[cam]
        self.m.cam_pos[i], self.m.cam_quat[i], self.m.cam_fovy[i] = pos, quat, fovy

    def render(self, cam, frame):
        m, d = self.m, self.d
        d.qpos[7 + 15:7 + 29] = frame["q"]
        d.qpos[7 + 12] = 0.0
        self.mj.mj_kinematics(m, d)
        self.mj.mj_camlight(m, d)
        r = self.renderer(cam)
        i = self.cid[cam]
        r.update_scene(d, camera=i)
        rgb = r.render()
        return self.bg.compose(r, rgb, d.cam_xpos[i], d.cam_xmat[i], float(m.cam_fovy[i]))

    def score(self, cam):
        return float(np.mean([np.sum(edges(self.render(cam, f)) * f["real"][cam][1]) for f in self.frames]))

    # ------------------------------------------------------------------ head
    def head_params(self, x):
        dx, dy, dz, pitch, yaw, roll, fovy = x
        return HEAD_URDF_POS + [dx, dy, dz], quat_from_mat(head_rotation(pitch, yaw, roll)), fovy

    def fit_head(self):
        from scipy.optimize import minimize

        def f(x):
            self.set_cam("cam_head", *self.head_params(x))
            return -self.score("cam_head")

        best = None
        for pitch in np.arange(20.0, 62.5, 2.5):
            for fovy in (40.0, 42.0, 44.0, 47.0, 50.0):
                v = f([0, 0, 0, pitch, 0, 0, fovy])
                if best is None or v < best[0]:
                    best = (v, [0, 0, 0, pitch, 0, 0, fovy])
        print(f"head grid: pitch {best[1][3]:.1f} fovy {best[1][6]:.1f} score {-best[0]:.4f}", flush=True)
        res = minimize(f, best[1], method="Powell", options=dict(xtol=1e-3, ftol=1e-5, maxfev=600),
                       bounds=[(-0.08, 0.08), (-0.05, 0.05), (-0.08, 0.08), (10, 75), (-10, 10), (-8, 8), (34, 60)])
        x = res.x
        print(f"head fit: offset {np.round(x[:3] * 100, 1)} cm, pitch {x[3]:.2f}, yaw {x[4]:.2f}, roll {x[5]:.2f}, "
              f"fovy {x[6]:.2f}, score {-res.fun:.4f}", flush=True)
        pos, quat, fovy = self.head_params(x)
        self.set_cam("cam_head", pos, quat, fovy)
        return dict(pos=np.round(pos, 5).tolist(), quat=np.round(quat, 6).tolist(), fovy=round(float(fovy), 3),
                    pitch_deg=round(float(x[3]), 2), yaw_deg=round(float(x[4]), 2), roll_deg=round(float(x[5]), 2),
                    score=round(-float(res.fun), 4))

    # ------------------------------------------------------------------ wrists
    def fit_wrist(self, cam, max_rot=0.0):
        """max_rot 0 (default): only the FOV; the orientation stays the one fitted from the background's motion
        in the v1 videos (fit_wrist_rotation.py), which is the more reliable measurement - the edge score
        also reacts to the glove model's shape and would turn the camera to make up for it."""
        from scipy.optimize import minimize
        R0 = mat_from_quat(self.quat0[cam])
        if max_rot <= 0:
            best = None
            for fovy in np.arange(46.0, 70.0, 0.5):
                self.set_cam(cam, self.pos0[cam], self.quat0[cam], fovy)
                v = self.score(cam)
                if best is None or v > best[0]:
                    best = (v, fovy)
            self.set_cam(cam, self.pos0[cam], self.quat0[cam], best[1])
            print(f"{cam} fit: v1 orientation, fovy {best[1]:.2f}, score {best[0]:.4f}", flush=True)
            return dict(pos=np.round(self.pos0[cam], 5).tolist(), quat=np.round(self.quat0[cam], 6).tolist(),
                        fovy=round(float(best[1]), 3), score=round(float(best[0]), 4))

        def params(x):
            return self.pos0[cam], quat_from_mat(R0 @ rotvec(np.radians(x[:3]))), x[3]

        def f(x):
            self.set_cam(cam, *params(x))
            return -self.score(cam)

        best = None
        for fovy in np.arange(48.0, 70.0, 2.0):
            v = f([0, 0, 0, fovy])
            if best is None or v < best[0]:
                best = (v, [0, 0, 0, fovy])
        res = minimize(f, best[1], method="Powell", options=dict(xtol=1e-3, ftol=1e-5, maxfev=300),
                       bounds=[(-max_rot, max_rot)] * 3 + [(40, 80)])
        pos, quat, fovy = params(res.x)
        self.set_cam(cam, pos, quat, fovy)
        print(f"{cam} fit: rotation {np.round(res.x[:3], 2)} deg, fovy {res.x[3]:.2f}, score {-res.fun:.4f}", flush=True)
        return dict(pos=np.round(pos, 5).tolist(), quat=np.round(quat, 6).tolist(), fovy=round(float(fovy), 3),
                    score=round(-float(res.fun), 4))

    # ------------------------------------------------------------------ sheet
    def sheet(self, path, n=4):
        rows = []
        for f in self.frames[:n]:
            tiles = []
            for cam in CAMS:
                real = f["real"][cam][0]
                sim = self.render(cam, f)
                h = 200
                rz = lambda im: cv2.resize(im, (int(im.shape[1] * h / im.shape[0]), h))  # noqa: E731
                blend = cv2.addWeighted(real, 0.5, sim, 0.5, 0)
                tiles += [rz(real), rz(sim), rz(blend)]
            rows.append(np.hstack(tiles))
        w = max(r.shape[1] for r in rows)
        rows = [np.pad(r, ((0, 0), (0, w - r.shape[1]), (0, 0))) for r in rows]
        img = cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR)
        cv2.imwrite(path, img)
        print(f"wrote {path} (per camera: real | sim | 50/50)")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=os.path.join(REPO, "datasets", "real_v2"))
    p.add_argument("--frames", default="0:0,4:0,8:0,12:0,16:0,20:0,24:0,30:0,6:120,18:120",
                   help="episode:frame list")
    p.add_argument("--out", default=OUT)
    p.add_argument("--sheet", default=os.path.join(REPO, "docs", "media", "v3", "cameras_v2.jpg"))
    p.add_argument("--no-fit", action="store_true", help="only render the sheet with the current calibration")
    p.add_argument("--cams", nargs="+", default=list(CAMS))
    p.add_argument("--wrist-max-rot", type=float, default=0.0,
                   help="deg: let the wrist cameras turn this far from their v1 orientation (0 = FOV only)")
    a = p.parse_args()
    frames = [tuple(int(v) for v in s.split(":")) for s in a.frames.split(",")]
    fit = Fitter(a.root, frames)
    calib = json.load(open(a.out)) if os.path.exists(a.out) else {}
    if not a.no_fit:
        for cam in a.cams:
            calib[cam] = fit.fit_head() if cam == "cam_head" else fit.fit_wrist(cam, a.wrist_max_rot)
        calib["_source"] = dict(dataset=os.path.relpath(a.root, REPO), frames=a.frames, splat="lab_light.ply")
        json.dump(calib, open(a.out, "w"), indent=2)
        print(f"wrote {a.out}")
    for cam in CAMS:
        if cam in calib and (a.no_fit or cam not in a.cams):
            fit.set_cam(cam, calib[cam]["pos"], calib[cam]["quat"], calib[cam]["fovy"])
    if a.sheet:
        os.makedirs(os.path.dirname(a.sheet), exist_ok=True)
        fit.sheet(a.sheet)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
