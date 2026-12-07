"""Push the saved ACT checkpoints of a finished run to the Hub with the plain LFS upload (no Xet).

From LABP2D, Xet uploads fail (requests to cas-server.xethub.hf.co hang for hours, 2026-11-21 and -22), while LFS
works at ~0.5 MB/s. Run with HF_HUB_DISABLE_XET=1. Uploads checkpoints/<step>/pretrained_model for every step,
the newest also to the repo root; skips what is already there; makes the repo public at the end with --public.

    HF_HUB_DISABLE_XET=1 python push_checkpoints_lfs.py CHECKPOINTS_DIR MODEL_REPO [--public]
"""
import os
import sys
import time
from pathlib import Path

assert os.environ.get("HF_HUB_DISABLE_XET") == "1", "run with HF_HUB_DISABLE_XET=1"
from huggingface_hub import HfApi  # noqa: E402


def log(msg):
    print(f"[push] {time.strftime('%F %T')} {msg}", flush=True)


def retry(what, fn):
    for attempt in range(1, 9):
        try:
            return fn()
        except Exception as err:  # noqa: BLE001  network: try again
            log(f"{what} failed (try {attempt}): {str(err).splitlines()[0][:200]}")
            time.sleep(60 * attempt)
    raise SystemExit(f"{what}: giving up")


def main():
    ck, repo = Path(sys.argv[1]), sys.argv[2]
    public = "--public" in sys.argv
    api = HfApi()
    steps = sorted(d.name for d in ck.iterdir() if d.name.isdigit() and (d / "pretrained_model" / "model.safetensors").exists())
    log(f"{len(steps)} checkpoints in {ck}: {steps} -> {repo}")
    retry("create repo", lambda: api.create_repo(repo, private=True, exist_ok=True))
    for s in steps:
        have = retry("list files", lambda: set(api.list_repo_files(repo)))
        if f"checkpoints/{s}/pretrained_model/model.safetensors" in have:
            log(f"{s} is on the Hub already")
            continue
        t = time.time()
        retry(f"upload {s}", lambda: api.upload_folder(repo_id=repo, folder_path=ck / s / "pretrained_model",
                                                       path_in_repo=f"checkpoints/{s}/pretrained_model",
                                                       commit_message=f"checkpoint {s}"))
        log(f"pushed checkpoint {s} in {time.time() - t:.0f} s")
    newest = steps[-1]
    retry("upload root", lambda: api.upload_folder(repo_id=repo, folder_path=ck / newest / "pretrained_model",
                                                   path_in_repo=".", commit_message=f"latest: checkpoint {newest}"))
    log(f"checkpoint {newest} is also at the repo root")
    if public:
        retry("make public", lambda: api.update_repo_settings(repo, private=False))
        log(f"https://huggingface.co/{repo} is public")
    log("done")


if __name__ == "__main__":
    main()
