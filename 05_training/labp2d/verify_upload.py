"""Check that every local checkpoint is on the Hub byte for byte, before the node is released.

For each CHECKPOINTS_DIR/<step>/pretrained_model: every file is in MODEL_REPO/checkpoints/<step>/pretrained_model
with the same size, and the large (LFS) files with the same sha256; the newest one's files are also at the repo
root; with --public the repo is public. Prints VERIFIED on the last line when all is well, else the problems.

    python verify_upload.py CHECKPOINTS_DIR MODEL_REPO [--public]
"""
import hashlib
import sys
from pathlib import Path

from huggingface_hub import HfApi


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ck, repo = Path(sys.argv[1]), sys.argv[2]
    api = HfApi()
    steps = sorted(d.name for d in ck.iterdir() if d.name.isdigit() and (d / "pretrained_model" / "model.safetensors").exists())
    remote = {f.path: f for f in api.list_repo_tree(repo, recursive=True, expand=True) if hasattr(f, "size")}
    problems, checked = [], 0
    targets = [(s, f"checkpoints/{s}/pretrained_model") for s in steps] + [(steps[-1], "")]
    for s, prefix in targets:
        for p in sorted((ck / s / "pretrained_model").iterdir()):
            rel = f"{prefix}/{p.name}" if prefix else p.name
            r = remote.get(rel)
            if r is None:
                problems.append(f"missing on the Hub: {rel}")
            elif r.size != p.stat().st_size:
                problems.append(f"size differs: {rel} (local {p.stat().st_size}, Hub {r.size})")
            elif r.lfs is not None and r.lfs.sha256 != sha256(p):
                problems.append(f"content differs: {rel}")
            else:
                checked += 1
    if "--public" in sys.argv and api.model_info(repo).private:
        problems.append("the repo is still private")
    for line in problems:
        print(line)
    print(f"{len(steps)} checkpoints {steps}, {checked} files match")
    print("VERIFIED" if not problems else f"NOT VERIFIED: {len(problems)} problems")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
