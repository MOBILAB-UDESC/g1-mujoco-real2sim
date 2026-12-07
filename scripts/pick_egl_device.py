"""Print the EGL device index of a GPU that does NOT drive a monitor (for MUJOCO_EGL_DEVICE_ID), or nothing.

Offscreen rendering (the robot's cameras, the splat background) on the GPU that also draws the desktop can
starve it: on the lab PC (AMD RX 550 with the monitor + Intel UHD 770 without) the desktop froze and the PC
had to restart. Used by run_sim.sh and the recorders when MUJOCO_EGL_DEVICE_ID is not set.

    python scripts/pick_egl_device.py          # e.g. "1"
"""

import glob
import os
import subprocess
import sys

VENDORS = {"0x8086": "intel", "0x1002": "amd", "0x10de": "nvidia"}


def busy_vendors():
    """GPU vendors (intel / amd / nvidia) that have a connected display output."""
    out = set()
    for card in glob.glob("/sys/class/drm/card[0-9]"):
        try:
            vendor = VENDORS.get(open(os.path.join(card, "device", "vendor")).read().strip())
        except OSError:
            continue
        for status in glob.glob(card + "-*/status"):
            if open(status).read().strip() == "connected":
                out.add(vendor)
    return out


PROBE = """
import mujoco
from OpenGL import GL
m = mujoco.MjModel.from_xml_string('<mujoco><worldbody><geom size="1"/></worldbody></mujoco>')
r = mujoco.Renderer(m, 8, 8); r.render()
print(GL.glGetString(GL.GL_RENDERER).decode())
"""


def main():
    busy = busy_vendors()
    for i in range(4):
        env = dict(os.environ, MUJOCO_GL="egl", MUJOCO_EGL_DEVICE_ID=str(i))
        try:
            name = subprocess.run([sys.executable, "-c", PROBE], env=env, capture_output=True, text=True,
                                  timeout=60).stdout.strip().splitlines()
        except subprocess.TimeoutExpired:
            continue
        if not name:
            continue
        name = name[-1].lower()
        vendor = "intel" if "intel" in name else "amd" if ("amd" in name or "radeon" in name) else \
            "nvidia" if "nvidia" in name else None
        if vendor and vendor not in busy:
            print(i)
            return


if __name__ == "__main__":
    main()
