"""Make a watchable mp4 of a LeRobot dataset's camera streams: head camera on top, both wrist cameras below.

    python -m g1lab.episodes_video datasets/pilot_v3 --out docs/media/v3/pilot_v3.mp4 [--episodes 0 1]

Reads the dataset's own video files (what a policy will be trained on), stacks the three views per frame,
writes H.264 (plays everywhere) with the episode number and frame on each frame.
"""

import argparse
import os

import av
import cv2
import numpy as np

CAMS = ("cam_head", "cam_left_wrist", "cam_right_wrist")


def decode_all(path):
    with av.open(path) as c:
        return [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root")
    p.add_argument("--out", required=True)
    p.add_argument("--episodes", type=int, nargs="*", default=None)
    p.add_argument("--width", type=int, default=960)
    p.add_argument("--lengths", type=int, nargs="*", default=None,
                   help="episode lengths in frames, for a dataset whose recorder has not finished yet")
    a = p.parse_args()
    frames = {c: decode_all(os.path.join(a.root, "videos", f"observation.images.{c}", "chunk-000", "file-000.mp4"))
              for c in CAMS}
    n = min(len(v) for v in frames.values())
    if a.lengths:          # a dataset still being recorded: its frame table is not readable yet
        ep_of = np.repeat(np.arange(len(a.lengths)), a.lengths)[:n]
        fi_of = np.concatenate([np.arange(k) for k in a.lengths])[:n]
    else:
        import pandas as pd
        data = pd.read_parquet(os.path.join(a.root, "data", "chunk-000", "file-000.parquet"),
                               columns=["episode_index", "frame_index"])
        ep_of, fi_of = data.episode_index.to_numpy(), data.frame_index.to_numpy()
    W = a.width
    hh = int(round(frames["cam_head"][0].shape[0] * W / frames["cam_head"][0].shape[1])) // 2 * 2
    ww = W // 2
    wh = int(round(frames["cam_left_wrist"][0].shape[0] * ww / frames["cam_left_wrist"][0].shape[1])) // 2 * 2
    out = av.open(a.out, "w")
    st = out.add_stream("libx264", rate=30)
    st.width, st.height, st.pix_fmt = W, hh + wh, "yuv420p"
    st.options = {"crf": "23", "preset": "veryfast"}
    keep = set(a.episodes) if a.episodes else None
    for i in range(n):
        ep, fi = int(ep_of[i]), int(fi_of[i])
        if keep is not None and ep not in keep:
            continue
        head = cv2.resize(frames["cam_head"][i], (W, hh), interpolation=cv2.INTER_AREA)
        lw = cv2.resize(frames["cam_left_wrist"][i], (ww, wh), interpolation=cv2.INTER_AREA)
        rw = cv2.resize(frames["cam_right_wrist"][i], (ww, wh), interpolation=cv2.INTER_AREA)
        img = np.vstack([head, np.hstack([lw, rw])])
        for text, org in ((f"episode {ep}  frame {fi}  ({fi / 30:.1f} s)", (10, 26)), ("head", (10, hh - 10)),
                          ("left wrist", (10, hh + wh - 10)), ("right wrist", (ww + 10, hh + wh - 10))):
            cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 1, cv2.LINE_AA)
        for pkt in st.encode(av.VideoFrame.from_ndarray(img, format="rgb24")):
            out.mux(pkt)
    for pkt in st.encode():
        out.mux(pkt)
    out.close()
    print(f"wrote {a.out} ({n} frames, episodes {sorted(set(ep_of.tolist()))})")


if __name__ == "__main__":
    main()
