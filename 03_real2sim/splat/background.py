"""The lab360 Gaussian splat as the background of the sim's camera images.

Every camera image is MuJoCo's render with everything that is not "foreground" replaced by the splat rendered
from the same camera: foreground = the robot (with gloves and wrist cameras), the desk, the cardboard box and
the wrapped box, i.e. what the robot touches or what moves. The rest of MuJoCo's scene (the hand-modelled
room, floor and walls) only shows where the splat has no coverage (alpha < 1).

    bg = SplatBackground(model)                       # calib/splat_align.json: alignment + crop boxes
    rgb = bg.compose(renderer, rgb, cam_id, cam_pos, cam_mat, fovy)   # right after renderer.render()

compose() re-renders the current scene of `renderer` as a segmentation image (one extra, cheap pass) to know
which pixels are foreground. Per episode, set_episode() moves the splat by a small random offset (camera-side,
so nothing is re-uploaded) and sets its brightness / tint with the scene's light randomisation.
"""

from __future__ import annotations

import json

import mujoco
import numpy as np

import lab_assets

from .renderer import SplatRenderer, crop, load_ply, transform_splats

# the splat is not in this repo: lab_assets/ (lab_assets.py: $G1_LAB_ASSETS, scripts/get_lab_assets.sh)
ALIGN_JSON = lab_assets.SPLAT_ALIGN
PLYS = lab_assets.SPLAT_PLY
FOREGROUND_ENV = ("desk", "cardboard_box", "wrapped_box")   # env/ bodies drawn by MuJoCo


def _rot(axis_angle):
    a = np.asarray(axis_angle, float)
    th = np.linalg.norm(a)
    if th < 1e-12:
        return np.eye(3)
    k = a / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


class SplatBackground:
    def __init__(self, model, quality="full", align=ALIGN_JSON, env_prefix="env/", crop_names=None,
                 foreground_env=FOREGROUND_ENV):
        """crop_names: which of the alignment's crop boxes to cut out (default all); foreground_env: env/
        bodies MuJoCo draws over the splat (calibration uses () and keeps the splat's own desk and boxes)."""
        cfg = json.load(open(align))
        self.cfg = cfg
        T = np.array(cfg["to_world"], float)
        splats = load_ply(lab_assets.splat_ply(quality))
        boxes = [b for b in cfg.get("crop", []) if crop_names is None or b.get("name") in crop_names]
        world = crop(transform_splats(splats, T), boxes)
        self.renderer = SplatRenderer(world)
        self.gain = np.ones(3) * float(cfg.get("light_gain", 1.0))
        self.offset = np.eye(4)        # world -> jittered world, applied to the camera instead of the splat
        self.enabled = True
        # foreground geoms: robot (all non-env bodies except the world) and the task objects
        fg_body = np.zeros(model.nbody, bool)
        for b in range(1, model.nbody):
            name = model.body(b).name
            if not name.startswith(env_prefix):
                fg_body[b] = True
            else:
                fg_body[b] = bool(foreground_env) and name[len(env_prefix):].startswith(tuple(foreground_env))
        # a body attached under a foreground body (panels, wrist cameras) counts as foreground too
        for b in range(1, model.nbody):
            p = model.body_parentid[b]
            while p > 0 and not fg_body[b]:
                fg_body[b] = fg_body[p]
                p = model.body_parentid[p]
        self.fg_geom = fg_body[model.geom_bodyid]
        self.fg_geom[model.geom_bodyid == 0] = False

    # ------------------------------------------------------------------------------ per episode
    def set_episode(self, rng=None, light_level=1.0, tint=(1.0, 1.0, 1.0), jitter_m=0.02, jitter_deg=1.5,
                    enabled=True):
        """New random offset of the splat (+-jitter_m, +-jitter_deg about a random axis) and brightness."""
        self.enabled = enabled
        self.gain = float(self.cfg.get("light_gain", 1.0)) * np.sqrt(max(light_level, 1e-3)) * np.asarray(tint, float)
        self.offset = np.eye(4)
        if rng is not None:
            axis = rng.normal(size=3)
            axis /= np.linalg.norm(axis)
            self.offset[:3, :3] = _rot(axis * np.radians(rng.uniform(-jitter_deg, jitter_deg)))
            self.offset[:3, 3] = rng.uniform(-jitter_m, jitter_m, 3) * [1, 1, 0.5]

    # ------------------------------------------------------------------------------ per image
    def foreground(self, renderer):
        """Boolean (H, W) mask of foreground pixels in the scene `renderer` holds (after update_scene).

        Like mujoco.Renderer's segmentation mode, but robust to multisampling: the offscreen buffer is resolved
        before it is read, so pixels on an object's outline carry a blend of two id colours (which made the
        stock decoder index out of range). Those pixels count as foreground when a foreground pixel touches them."""
        import cv2
        sc = renderer.scene
        flags = sc.flags.copy()
        sc.flags[mujoco.mjtRndFlag.mjRND_SEGMENT] = True
        sc.flags[mujoco.mjtRndFlag.mjRND_IDCOLOR] = True
        try:
            if renderer._gl_context:
                renderer._gl_context.make_current()
            mujoco.mjr_render(renderer._rect, sc, renderer._mjr_context)
            raw = np.empty((renderer.height, renderer.width, 3), np.uint8)
            mujoco.mjr_readPixels(raw, None, renderer._rect, renderer._mjr_context)
        finally:
            np.copyto(sc.flags, flags)
        raw = raw[::-1].astype(np.int64)
        segid = raw[..., 0] + (raw[..., 1] << 8) + (raw[..., 2] << 16)     # 0 = nothing, k = scene geom k-1
        n = sc.ngeom
        lut = np.zeros(n + 1, bool)
        for k in range(n):
            g = sc.geoms[k]
            if g.segid >= 0 and g.objtype == int(mujoco.mjtObj.mjOBJ_GEOM) and g.segid + 1 <= n:
                lut[g.segid + 1] = self.fg_geom[g.objid]
        valid = segid <= n
        fg = np.zeros(segid.shape, bool)
        fg[valid] = lut[segid[valid]]
        if not valid.all():
            near_fg = cv2.dilate(fg.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
            fg |= ~valid & near_fg
        return fg

    def compose(self, renderer, rgb, cam_pos, cam_mat, fovy):
        if not self.enabled:
            return rgb
        h, w = rgb.shape[:2]
        fg = self.foreground(renderer)
        # the splat moved by `offset` == the camera moved by its inverse
        inv = np.linalg.inv(self.offset)
        pos = inv[:3, :3] @ np.asarray(cam_pos, float) + inv[:3, 3]
        mat = inv[:3, :3] @ np.asarray(cam_mat, float).reshape(3, 3)
        col, alpha = self.renderer.render(pos, mat, fovy, w, h)
        bg = col * self.gain * 255.0 + (1.0 - alpha[..., None]) * rgb.astype(np.float32)
        # soften the mask edge by one pixel so the robot's outline does not look cut out
        m = fg.astype(np.float32)
        import cv2
        m = cv2.GaussianBlur(m, (3, 3), 0.6)[..., None]
        out = m * rgb.astype(np.float32) + (1.0 - m) * bg
        return np.clip(out, 0, 255).astype(np.uint8)
