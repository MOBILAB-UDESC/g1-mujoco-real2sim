"""Train ACT with lerobot-train and push every checkpoint to the Hugging Face Hub as soon as it is saved.

Made for free Google Colab (05_training/colab/train_act_colab.ipynb), where a session can end at any time:
the Hub repo is the only place that has to survive. Each saved checkpoint goes to
    <MODEL_REPO>/checkpoints/<step>/pretrained_model/    every checkpoint (the policy)
    <MODEL_REPO>/  (root)                                the newest one, so from_pretrained(MODEL_REPO) gets it
    <MODEL_REPO>/checkpoints/<step>/training_state/      the newest one only (optimizer, scheduler, rng, step)
Started again in a new session, it downloads the newest checkpoint with its training_state from the Hub and
resumes from it (lerobot-train --resume). When the last step is up, the model repo is made public (--public).

    python train_act_hub.py --dataset mobilab-udesc/g1_box_into_box_sim_scripted_v3 \
        --model mobilab-udesc/act-g1-box-into-box-sim-v3 --steps 100000 --save-freq 20000 --public

Needs lerobot[training] (0.7.x) and a Hugging Face token with write access (HF_TOKEN or `hf auth login`).
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
from huggingface_hub import HfApi, snapshot_download  # noqa: E402

STEP_DIR = re.compile(r"^\d{6,}$")


def log(msg):
    print(f"[train_act_hub] {time.strftime('%H:%M:%S')} {msg}", flush=True)


def hub_steps(api, repo):
    """{step: has_training_state} for the checkpoints in the model repo."""
    steps = {}
    try:
        files = api.list_repo_files(repo)
    except Exception:  # noqa: BLE001  repo does not exist yet
        return steps
    for f in files:
        m = re.match(r"checkpoints/(\d+)/(pretrained_model|training_state)/", f)
        if m:
            s = int(m.group(1))
            steps[s] = steps.get(s, False) or m.group(2) == "training_state"
    return steps


def restore_from_hub(api, repo, ck_dir):
    """Download the newest checkpoint that has a training_state; returns its step or None."""
    resumable = sorted(s for s, ts in hub_steps(api, repo).items() if ts)
    if not resumable:
        return None
    step = resumable[-1]
    name = f"{step:06d}"
    log(f"resuming: downloading checkpoint {name} (policy + training state) from {repo}")
    tmp = ck_dir.parent / "_download"
    snapshot_download(repo, local_dir=tmp, allow_patterns=[f"checkpoints/{name}/*"])
    ck_dir.mkdir(parents=True, exist_ok=True)
    if (ck_dir / name).exists():
        shutil.rmtree(ck_dir / name)
    shutil.move(str(tmp / "checkpoints" / name), str(ck_dir / name))
    shutil.rmtree(tmp, ignore_errors=True)
    last = ck_dir / "last"
    if last.is_symlink() or last.exists():
        last.unlink()
    last.symlink_to(name)
    return step


class Uploader(threading.Thread):
    """Pushes each checkpoint once lerobot has finished writing it (checkpoints/last points to it or a later one)."""

    def __init__(self, api, repo, ck_dir, dry=False):
        super().__init__(daemon=True)
        self.api, self.repo, self.ck, self.dry = api, repo, ck_dir, dry
        self.stop = threading.Event()
        self.pushed = set(hub_steps(api, repo)) if not dry else set()
        self.error = None

    def complete(self):
        last = self.ck / "last"
        if not last.is_symlink():
            return []
        newest = int(os.readlink(last).rstrip("/").split("/")[-1])
        return sorted(int(d.name) for d in self.ck.iterdir()
                      if STEP_DIR.match(d.name) and int(d.name) <= newest
                      and (d / "pretrained_model" / "model.safetensors").exists())

    def push(self, step):
        name = f"{step:06d}"
        src = self.ck / name
        if self.dry:
            log(f"(dry run) would push checkpoint {name}: {sorted(p.name for p in src.iterdir())}")
            return
        self.api.create_repo(self.repo, private=True, exist_ok=True)
        self.api.upload_folder(repo_id=self.repo, folder_path=src / "pretrained_model",
                               path_in_repo=f"checkpoints/{name}/pretrained_model",
                               commit_message=f"checkpoint {name}")
        self.api.upload_folder(repo_id=self.repo, folder_path=src / "pretrained_model", path_in_repo=".",
                               commit_message=f"latest: checkpoint {name}")
        if (src / "training_state").exists():   # for resuming in another session: only the newest is kept
            self.api.upload_folder(repo_id=self.repo, folder_path=src / "training_state",
                                   path_in_repo=f"checkpoints/{name}/training_state",
                                   commit_message=f"training state {name} (for resuming)")
            for s, ts in hub_steps(self.api, self.repo).items():
                if ts and s != step:
                    self.api.delete_folder(f"checkpoints/{s:06d}/training_state", repo_id=self.repo,
                                           commit_message=f"drop training state {s:06d} (newer one is up)")

    def pass_once(self):
        for step in self.complete():
            if step in self.pushed:
                continue
            for attempt in range(1, 6):
                try:
                    self.push(step)
                    self.pushed.add(step)
                    log(f"pushed checkpoint {step:06d} to https://huggingface.co/{self.repo}")
                    break
                except Exception as err:  # noqa: BLE001  network: retry
                    self.error = err
                    log(f"push of {step:06d} failed (try {attempt}): {str(err).splitlines()[0][:150]}")
                    time.sleep(30 * attempt)

    def run(self):
        while not self.stop.is_set():
            self.pass_once()
            self.stop.wait(30)


def train(args, out, resume):
    if resume:
        cmd = ["lerobot-train", "--resume=true",
               f"--config_path={out / 'checkpoints' / 'last' / 'pretrained_model' / 'train_config.json'}",
               f"--steps={args.steps}",   # can extend a finished run
               f"--output_dir={out}"]     # else lerobot uses the folder saved in the checkpoint's config
    else:
        cmd = ["lerobot-train", f"--dataset.repo_id={args.dataset}", "--policy.type=act",
               f"--policy.device={args.device}", "--policy.push_to_hub=false", f"--output_dir={out}",
               f"--job_name={args.job_name}", f"--steps={args.steps}", f"--save_freq={args.save_freq}",
               f"--batch_size={args.batch}", f"--num_workers={args.workers}", f"--log_freq={args.log_freq}"]
    cmd += args.extra
    log("running: " + " ".join(cmd))
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=0)
    buf, last_bar = b"", 0.0
    while True:   # lerobot's own log lines in full; its progress bar (\r updates) once a minute
        chunk = p.stdout.read(4096)
        if not chunk:
            break
        buf += chunk
        parts = re.split(rb"[\r\n]", buf)
        buf = parts.pop()
        for raw in parts:
            line = raw.decode(errors="replace").strip()
            if not line:
                continue
            if line.startswith("Training:") or re.match(r"^\s*\d+%\|", line):
                if time.time() - last_bar > 60:
                    print(line[:160], flush=True)
                    last_bar = time.time()
            else:
                print(line[:400], flush=True)
    return p.wait()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--model", required=True, help="model repo for the checkpoints (created private)")
    ap.add_argument("--out", default="/content/outputs", help="local work folder (the run goes in OUT/JOB_NAME)")
    ap.add_argument("--job-name", default="act")
    ap.add_argument("--steps", type=int, default=100000)
    ap.add_argument("--save-freq", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--log-freq", type=int, default=200)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--public", action="store_true", help="make the model repo public after the last step is up")
    ap.add_argument("--dry-push", action="store_true", help="test: do not touch the Hub")
    ap.add_argument("extra", nargs="*", help="more lerobot-train arguments (after --)")
    args = ap.parse_args()

    api = HfApi()
    out = Path(args.out) / args.job_name
    ck = out / "checkpoints"
    final = args.steps
    done = hub_steps(api, args.model) if not args.dry_push else {}
    if final in done:
        log(f"checkpoint {final:06d} is on the Hub already - training is finished")
    else:
        resume = False
        if (ck / "last" / "pretrained_model" / "train_config.json").exists() and (ck / "last" / "training_state").is_dir():
            resume = True                     # same session, run again: continue from the local checkpoint
            log(f"resuming from the local checkpoint {os.readlink(ck / 'last')}")
        elif not args.dry_push and restore_from_hub(api, args.model, ck) is not None:
            resume = True
        elif out.exists():
            shutil.rmtree(out)                # a start that never saved: lerobot-train refuses an existing folder
        up = Uploader(api, args.model, ck, dry=args.dry_push)
        up.start()
        rc = train(args, out, resume)
        up.stop.set()
        up.join()
        up.pass_once()                        # whatever was saved at the very end
        if rc != 0:
            log(f"lerobot-train ended with exit code {rc} - run this again to resume from the last checkpoint")
            sys.exit(rc)
        if final not in up.pushed:
            log(f"training ended but checkpoint {final:06d} is not on the Hub ({up.error}) - run this again")
            sys.exit(1)
    if args.public and not args.dry_push:
        api.update_repo_settings(args.model, private=False)
        log(f"https://huggingface.co/{args.model} is public")
    log("done")


if __name__ == "__main__":
    main()
