"""Where the lab capture lives: the Gaussian splat and everything made from it. Not in this (public) repo.

The splat is a 3D scan of a real room, so it is kept out of git. The sim looks for it in one folder:
$G1_LAB_ASSETS, default <repo>/lab_assets (gitignored). MobiLab members get the lab's own capture with
scripts/get_lab_assets.sh (a private repo). Anyone else puts their own splat there (03_real2sim/README.md,
"Bring your own Gaussian splat"); without one the sim runs with the hand-modelled room.

    lab_assets/
      splat/<name>.ply            3D Gaussian splat (standard 3DGS .ply). lab_light.ply is used by default
                                  (--splat-quality light), lab_full.ply with --splat-quality full
      splat/splat_align.json      splat -> sim world: to_world 4x4, crop boxes, light gain (tools/fit_splat.py)
      viewer/                     what MuJoCo's own viewer window shows around the desk (optional, made from the
                                  splat by tools/make_lab360_room.py, make_lab360_skybox.py, make_lab360_mesh.py)
      capture/                    optional: the raw capture exports the tools read (e.g. lab_background_200000.obj)
"""

import os

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
ROOT = os.environ.get("G1_LAB_ASSETS", os.path.join(REPO, "lab_assets"))

SPLAT_DIR = os.path.join(ROOT, "splat")
SPLAT_PLY = {"light": os.path.join(SPLAT_DIR, "lab_light.ply"), "full": os.path.join(SPLAT_DIR, "lab_full.ply")}
SPLAT_ALIGN = os.path.join(SPLAT_DIR, "splat_align.json")
VIEWER_DIR = os.path.join(ROOT, "viewer")
CAPTURE_DIR = os.environ.get("LAB360", os.path.join(ROOT, "capture"))

HOW_TO_GET = ("lab members: scripts/get_lab_assets.sh; anyone else: put your own splat in "
              f"{SPLAT_DIR} (03_real2sim/README.md, 'Bring your own Gaussian splat')")


def splat_ply(quality="light"):
    """The .ply for --splat-quality (light / full, or a path to any .ply)."""
    return SPLAT_PLY.get(quality, quality)


def have_splat(quality="light"):
    """True when the splat and its alignment to the sim are there."""
    return os.path.exists(splat_ply(quality)) and os.path.exists(SPLAT_ALIGN)


def viewer(name):
    return os.path.join(VIEWER_DIR, name)
