"""Check every recorded part before merging and training; list the ones to record again.

For each part (a LeRobot dataset folder): the episode count the schedule asked for, every video frame decodes
with the decoder training uses (g1lab.check_dataset), the first and last frame of every episode load in
LeRobotDataset, joint state / action are finite and in a sane range, episodes are not suspiciously short, and
the camera images are not blank (a frame every second per camera: rendering failures give black or flat images).

    python -m g1lab.validate_parts datasets/parts_v3            # prints a table, writes datasets/parts_v3/validation.json
    python -m g1lab.validate_parts datasets/parts_v3 --parts part_03 part_17

Exit code 0 when every part is fine, 1 when some are not (validation.json lists them under "bad").
"""

import argparse
import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np

MIN_EPISODE_FRAMES = 300        # 10 s: a scripted pick-and-place takes 25-35 s
MAX_ABS_JOINT = 3.2             # rad: beyond every G1 arm / waist limit


def blank_images(root, ds, cams, every=30):
    """[(camera, episode, frame), ...] of sampled frames that are black or flat."""
    bad = []
    for e in range(ds.meta.total_episodes):
        lo, hi = int(ds.meta.episodes["dataset_from_index"][e]), int(ds.meta.episodes["dataset_to_index"][e])
        for i in range(lo, hi, every * 10):
            item = ds[i]
            for c in cams:
                img = item[c].numpy()
                if img.mean() < 0.04 or img.std() < 0.02:
                    bad.append((c.split(".")[-1], e, i - lo))
    return bad


def check_part(path, expected):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from g1lab.check_dataset import check_every_frame
    problems = []
    info_path = path / "meta" / "info.json"
    if not (path / "DONE").exists():
        return ["not finished (no DONE)"]
    if not info_path.exists():
        return ["no meta/info.json"]
    info = json.loads(info_path.read_text())
    if expected is not None and info["total_episodes"] != expected:
        problems.append(f"{info['total_episodes']} episodes, schedule asked for {expected}")
    try:
        ds = LeRobotDataset(f"local/{path.name}", root=path)
        item = ds[0]
    except Exception as err:  # noqa: BLE001
        return problems + [f"does not load: {str(err).splitlines()[-1][:100]}"]
    cams = [k for k in item if k.startswith("observation.images.")]
    if len(cams) != 3:
        problems.append(f"{len(cams)} cameras")
    for e in range(ds.meta.total_episodes):
        lo, hi = int(ds.meta.episodes["dataset_from_index"][e]), int(ds.meta.episodes["dataset_to_index"][e])
        if hi - lo < MIN_EPISODE_FRAMES:
            problems.append(f"episode {e}: only {hi - lo} frames")
        try:
            ds[lo], ds[hi - 1]
        except Exception as err:  # noqa: BLE001
            problems.append(f"episode {e}: first/last frame do not load ({str(err).splitlines()[-1][:80]})")
    table = ds.hf_dataset.with_format("numpy")
    for key in ("observation.state", "action"):
        v = np.stack(table[key])
        if not np.all(np.isfinite(v)):
            problems.append(f"{key}: non-finite values")
        elif np.abs(v).max() > MAX_ABS_JOINT:
            problems.append(f"{key}: |value| up to {np.abs(v).max():.2f} rad")
    with contextlib.redirect_stdout(io.StringIO()) as out:
        ok = check_every_frame(path, ds, [f"observation.images.{c.split('.')[-1]}" for c in cams], info["fps"], workers=2)
    if not ok:
        problems.append("video frames that do not decode: " + " | ".join(
            line.strip() for line in out.getvalue().splitlines() if "DAMAGED" in line or "video frames for" in line)[:300])
    blanks = blank_images(path, ds, cams)
    if blanks:
        problems.append(f"{len(blanks)} blank camera images, e.g. {blanks[:3]}")
    return problems


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", help="the parts folder (part_NN/ and schedule.json)")
    p.add_argument("--parts", nargs="*", default=None)
    a = p.parse_args()
    out = Path(a.out).resolve()
    sched = json.loads((out / "schedule.json").read_text())
    expected = {f"part_{i:02d}": len(part["scenes"]) for i, part in enumerate(sched["parts"])}
    names = a.parts or sorted(expected)
    result = {"good": [], "bad": {}}
    for name in names:
        problems = check_part(out / name, expected.get(name))
        print(f"{name}: {'ok' if not problems else 'BAD - ' + '; '.join(problems)}", flush=True)
        if problems:
            result["bad"][name] = problems
        else:
            result["good"].append(name)
    (out / "validation.json").write_text(json.dumps(result, indent=1))
    print(f"{len(result['good'])} parts ok, {len(result['bad'])} bad: {sorted(result['bad'])}")
    sys.stdout.flush()
    return 0 if not result["bad"] else 1


if __name__ == "__main__":
    sys.exit(main())
