#!/usr/bin/env bash
# Get MobiLab's lab capture (Gaussian splat + what is made from it) into lab_assets/ - lab members only.
#
# The splat is a 3D scan of the lab, so it lives in a private repo, not in this one. With read access to it:
#   scripts/get_lab_assets.sh            clone into lab_assets/ (or pull when it is already there)
# Without access, use your own splat: 03_real2sim/README.md, "Bring your own Gaussian splat".
# Another folder: G1_LAB_ASSETS=/path scripts/get_lab_assets.sh (and export G1_LAB_ASSETS for the sim).
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="${G1_LAB_ASSETS:-$REPO/lab_assets}"
URL="${LAB_ASSETS_URL:-https://github.com/MOBILAB-UDESC/g1-mujoco-real2sim-lab-assets.git}"

if [ -d "$DEST/.git" ]; then
  echo "[lab_assets] updating $DEST"
  git -C "$DEST" pull --ff-only
elif [ -e "$DEST" ] && [ -n "$(ls -A "$DEST" 2>/dev/null)" ]; then
  echo "[lab_assets] $DEST exists and is not a clone of the lab assets repo: leaving it alone" >&2
  exit 1
else
  echo "[lab_assets] cloning the lab assets into $DEST (private repo: needs read access)"
  if ! git clone "$URL" "$DEST"; then
    echo "[lab_assets] could not clone $URL. No access? Use your own splat instead:" >&2
    echo "             03_real2sim/README.md, 'Bring your own Gaussian splat'" >&2
    exit 1
  fi
fi
ls "$DEST/splat"/*.ply "$DEST/splat/splat_align.json" >/dev/null && echo "[lab_assets] ok: $(ls "$DEST/splat")"
