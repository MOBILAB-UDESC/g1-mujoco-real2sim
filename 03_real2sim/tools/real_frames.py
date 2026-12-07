"""Read frames and joint states from a LeRobot v3.0 dataset (e.g. the real V2 recordings), for calibration.

    from real_frames import RealDataset
    ds = RealDataset("datasets/real_v2")
    img = ds.frame("cam_head", episode=3, index=120)        # RGB uint8 (H, W, 3)
    q = ds.state(episode=3, index=120)                       # observation.state (14 or 15)

    python 03_real2sim/tools/real_frames.py datasets/real_v2 --episodes 0 5 --frames 0 200 --out /tmp/v2refs
"""

import argparse
import os

import numpy as np


class RealDataset:
    def __init__(self, root):
        import pandas as pd
        self.root = root
        self.episodes = pd.read_parquet(os.path.join(root, "meta", "episodes", "chunk-000", "file-000.parquet"))
        self.data = pd.read_parquet(os.path.join(root, "data", "chunk-000", "file-000.parquet"))
        self._containers = {}

    def length(self, episode):
        return int(self.episodes.loc[self.episodes.episode_index == episode, "length"].iloc[0])

    def state(self, episode, index):
        row = self.data[(self.data.episode_index == episode) & (self.data.frame_index == index)].iloc[0]
        return np.asarray(row["observation.state"], float)

    def states(self, episode):
        rows = self.data[self.data.episode_index == episode].sort_values("frame_index")
        return np.stack(rows["observation.state"].to_numpy())

    def frame(self, cam, episode, index, fps=30.0):
        import av
        e = self.episodes[self.episodes.episode_index == episode].iloc[0]
        key = f"videos/observation.images.{cam}"
        path = os.path.join(self.root, "videos", f"observation.images.{cam}",
                            f"chunk-{int(e[key + '/chunk_index']):03d}", f"file-{int(e[key + '/file_index']):03d}.mp4")
        t = float(e[key + "/from_timestamp"]) + index / fps
        c = self._containers.get(path)
        if c is None:
            c = self._containers[path] = av.open(path)
        stream = c.streams.video[0]
        c.seek(int(max(0.0, t - 1.0) / stream.time_base), stream=stream, backward=True)
        best = None
        for fr in c.decode(stream):
            ft = float(fr.pts * stream.time_base)
            if ft >= t - 0.5 / fps:
                best = fr
                break
        return best.to_ndarray(format="rgb24")


def main():
    import cv2
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root")
    p.add_argument("--episodes", type=int, nargs="+", default=[0])
    p.add_argument("--frames", type=int, nargs="+", default=[0])
    p.add_argument("--cams", nargs="+", default=["cam_head", "cam_left_wrist", "cam_right_wrist"])
    p.add_argument("--out", required=True)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ds = RealDataset(a.root)
    for ep in a.episodes:
        np.save(os.path.join(a.out, f"ep{ep:03d}_state.npy"), ds.states(ep))
        for f in a.frames:
            if f >= ds.length(ep):
                continue
            for cam in a.cams:
                cv2.imwrite(os.path.join(a.out, f"ep{ep:03d}_f{f:04d}_{cam}.png"),
                            cv2.cvtColor(ds.frame(cam, ep, f), cv2.COLOR_RGB2BGR))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
