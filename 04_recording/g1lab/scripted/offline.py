"""The lab simulator without DDS, cameras or real time, behind the same interface as G1Arms.

    robot = OfflineRobot(wrap_scale=(1.08, 1.06, 1.07), seed=3)

It owns a private g1_xr_sim.G1XrSim (same model, same PD law, same scene randomisation and success check) and
advances its physics by one control tick (1/30 s) per tick() call, as fast as the PC computes it. For trying
scripted policies and for feasibility sweeps: an episode takes a few seconds instead of half a minute, and
nothing is rendered. Recording still needs the real simulator (the images).
"""

import json
import os
import sys
import time

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
for p in (os.path.join(REPO, "01_teleop", "g1sim"), os.path.join(REPO, "02_wrist_cameras"),
          os.path.join(REPO, "03_real2sim")):
    if p not in sys.path:
        sys.path.insert(0, p)

RATE = 30.0
WAIST = 12


class OfflineRobot:
    sim = True
    offline = True
    waist = True

    def __init__(self, wrap_scale=(1.0, 1.0, 1.0), seed=None, randomize=True, rigid_box=False, images=False,
                 extra_args=(), overview=None):
        """images: render the three cameras every tick, in this process, exactly as the image server would
        publish them (per-camera size, splat background, camera effects, JPEG) - a frame-exact recorder
        that no slow PC can make drop or repeat frames. extra_args: more simulator flags (e.g. --grip firm)."""
        import g1_xr_sim as G
        argv = ["--scene", "lab", "--no-viewer", "--no-camera", "--wrap-scale", *[str(float(s)) for s in wrap_scale]]
        if randomize:
            argv += ["--randomize"] + (["--seed", str(seed)] if seed is not None else [])
        if rigid_box:
            argv.append("--rigid-box")
        argv += list(extra_args)
        if not (images or overview) and "--background" not in argv:
            argv += ["--background", "room"]       # nothing is rendered: don't load the splat
        self.G = G
        self.s = G.G1XrSim(G.parse_args(argv))
        self.cams = None
        self.images_on = images or bool(overview)   # the recorder turns rendering off for its dry runs
        self.want_images = images
        self.image_sizes = None
        self.overview = None
        if overview:                # mp4 of the third-person camera, one frame per recorded frame
            import av
            w, h = self.s.args.camera_sizes["cam_overview"]
            self._ov_file = av.open(overview, "w")
            self.overview = self._ov_file.add_stream("libx264", rate=30)
            self.overview.width, self.overview.height, self.overview.pix_fmt = w, h, "yuv420p"
            self.overview.options = {"crf": "22", "preset": "veryfast"}
        if images or overview:
            import threading
            self.cams = G.CameraRenderer(self.s.model, self.s.args)
            self._lock = threading.Lock()
            self.camera_names = [n for names in self.s.cameras.values() for n in names] if images else []
            self.shadows = {"cam_head"} if self.s.args.camera_shadows in ("head", "all") else set()
            if self.s.args.camera_shadows == "all":
                self.shadows = set(self.camera_names)
            sizes = getattr(self.s.args, "camera_sizes", {})
            self.image_sizes = {n: (sizes[n][1], sizes[n][0], 3) for n in self.camera_names} if sizes else None
        self._q = np.array(self.s.arm_home, float)
        self._tau = np.zeros(14)
        self._waist = 0.0
        self._time = 0.0
        self.tick()

    # ------------------------------------------------------------------ time
    def tick(self):
        """One control period of physics with the current command held."""
        s, G = self.s, self.G
        s.cmd[0][:] = 0.0
        s.cmd[0][WAIST] = self._waist
        s.cmd[0][G.ARMS] = self._q
        s.cmd[1][:] = 0.0
        s.cmd[2], s.cmd[3] = G.HOLD_KP, G.HOLD_KD
        s.cmd[4][:] = 0.0
        s.cmd[4][G.ARMS] = self._tau
        self._time += 1.0 / RATE
        while s.data.time < self._time:
            s.last_cmd_time = time.monotonic()
            s.loco_step()
            s.apply_pd()
            mujoco.mj_step(s.model, s.data)

    # ----------------------------------------------------------------- G1Arms
    def state(self):
        q = self.s.data.sensordata[:self.G.NUM_BODY_MOTORS]
        return np.append(q[self.G.ARMS], q[WAIST]).astype(np.float32)

    def last_command(self):
        return np.append(self._q, self._waist).astype(np.float32)

    def observe(self):
        return {"state": self.state(), "images": self.images()}

    def images(self):
        """{cam_head, cam_left_wrist, cam_right_wrist: RGB uint8} of the current state (empty without images)."""
        if self.cams is None or not self.images_on:
            return {}
        if self.overview is not None:
            import av
            ov = self.cams.capture(self.s.data, self._lock, ["cam_overview"], {"cam_overview"}, jpeg=False)
            for pkt in self.overview.encode(av.VideoFrame.from_ndarray(ov["cam_overview"], format="rgb24")):
                self._ov_file.mux(pkt)
        return self.cams.capture(self.s.data, self._lock, self.camera_names, self.shadows) if self.want_images else {}

    def close(self):
        """Finish the overview video (if any)."""
        if self.overview is not None:
            for pkt in self.overview.encode():
                self._ov_file.mux(pkt)
            self._ov_file.close()
            self.overview = None

    def command(self, q, tau=None):
        q = np.asarray(q, float).reshape(-1)
        if q.size == 15:
            self._waist = float(np.clip(q[14], -1.0, 1.0))
        self._q = q[:14].copy()
        self._tau = np.zeros(14) if tau is None else np.asarray(tau, float).reshape(14)

    def sim_state(self):
        s = self.s
        mujoco.mj_kinematics(s.model, s.data)
        state = dict(s.task.object_poses(s.data))
        state["success"] = s.task.success(s.data)
        return state

    def success(self):
        return bool(self.sim_state()["success"])

    def snapshot(self):
        """Everything needed to rewind the simulation to now (restore)."""
        m, d = self.s.model, self.s.data
        spec = mujoco.mjtState.mjSTATE_INTEGRATION
        state = np.empty(mujoco.mj_stateSize(m, spec))
        mujoco.mj_getState(m, d, state, spec)
        task = self.s.task
        return dict(state=state, q=self._q.copy(), waist=self._waist, tau=self._tau.copy(), time=self._time,
                    parked=task.parked, scene=task.scene)

    def restore(self, snap):
        m, d = self.s.model, self.s.data
        mujoco.mj_setState(m, d, snap["state"], mujoco.mjtState.mjSTATE_INTEGRATION)
        self._q, self._waist, self._tau, self._time = snap["q"].copy(), snap["waist"], snap["tau"].copy(), snap["time"]
        self.s.task.parked, self.s.task.scene = snap["parked"], snap["scene"]
        mujoco.mj_forward(m, d)

    def reset_sim(self, category=1):
        want = None
        if isinstance(category, str) and category.lstrip().startswith("{"):
            want = json.loads(category)
        self.s.reset(robot=False, want=want)
        mujoco.mj_forward(self.s.model, self.s.data)
        for _ in range(20):
            self.tick()
