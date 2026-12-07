"""Check that a dataset folder on the Hugging Face Hub is byte-identical to the local copy (meta/, data/, videos/).

Every local file must be on the Hub with the same size, and LFS files (parquet, mp4) with the same sha256; plain
files are compared by their git blob id. Files on the Hub outside these folders (parts/, README.md, ...) are ignored.

    python scripts/hub_matches_local.py LOCAL_DIR REPO_ID        # exit 0 = identical, 1 = differences (listed)
"""
import hashlib
import sys
from pathlib import Path

from huggingface_hub import HfApi

FOLDERS = ("meta", "data", "videos")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def git_blob(path):
    data = Path(path).read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def main(local, repo):
    local = Path(local)
    api = HfApi()
    remote = {}
    for folder in FOLDERS:
        for f in api.list_repo_tree(repo, path_in_repo=folder, repo_type="dataset", recursive=True, expand=True):
            if hasattr(f, "size"):
                remote[f.path] = f
    problems = []
    files = sorted(p for folder in FOLDERS for p in (local / folder).rglob("*") if p.is_file())
    for p in files:
        rel = p.relative_to(local).as_posix()
        r = remote.get(rel)
        if r is None:
            problems.append(f"missing on the Hub: {rel}")
        elif r.size != p.stat().st_size:
            problems.append(f"size differs: {rel} (local {p.stat().st_size}, Hub {r.size})")
        elif r.lfs is not None:
            if r.lfs.sha256 != sha256(p):
                problems.append(f"content differs: {rel}")
        elif r.blob_id != git_blob(p):
            problems.append(f"content differs: {rel}")
    extra = sorted(set(remote) - {p.relative_to(local).as_posix() for p in files})
    problems += [f"on the Hub but not local: {e}" for e in extra]
    for line in problems[:30]:
        print(line)
    print(f"{len(files)} local files, {len(remote)} on the Hub: {'identical' if not problems else f'{len(problems)} problems'}")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))
