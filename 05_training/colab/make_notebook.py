"""Build train_act_colab.ipynb from train_act_hub.py (the script is embedded, so the notebook needs no repo access).

    python 05_training/colab/make_notebook.py
"""
import json
from pathlib import Path

HERE = Path(__file__).parent
SCRIPT = (HERE / "train_act_hub.py").read_text()


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


cells = [
    md("""
# ACT on the G1 box-into-box sim dataset (Google Colab)

Trains ACT (LeRobot 0.7.0) on [`mobilab-udesc/g1_box_into_box_sim_scripted_v3`](https://huggingface.co/datasets/mobilab-udesc/g1_box_into_box_sim_scripted_v3)
(200 episodes) for 100k steps. Every 20k steps the checkpoint is pushed to
[`mobilab-udesc/act-g1-box-into-box-sim-v3`](https://huggingface.co/mobilab-udesc/act-g1-box-into-box-sim-v3) as soon as it is saved
(`checkpoints/<step>/pretrained_model`, the newest also at the repo root); the model is made public after the last one.

**Before running**
1. *Runtime → Change runtime type → L4 GPU* (T4 works too, slower).
2. Secrets (key icon on the left): add `HF_TOKEN` = a Hugging Face token with write access to mobilab-udesc, and switch on
   *Notebook access* (otherwise step 3 waits for a "Grant access" dialog).
3. *Runtime → Run all*.

**If the session ends** (Colab stops after some hours, or when the tab is idle): reconnect and *Run all* again.
It downloads the newest checkpoint (with its optimizer state) from the Hub and continues from there - at most one
checkpoint interval (20k steps) is redone. Keep this tab open while it trains.
"""),
    code("""
# 1. GPU
import subprocess
gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True)
assert gpu.returncode == 0, "No GPU: Runtime -> Change runtime type -> L4 GPU, then Run all"
print(gpu.stdout)
"""),
    code("""
# 2. LeRobot 0.7.0 (same family as the LABP2D image that trained on this dataset)
!pip install -q "lerobot[training]==0.7.0"
# video decoding: torchcodec must match this torch build; if it does not, LeRobot falls back to PyAV by itself
check = subprocess.run(["python", "-c", "import torch, torchcodec.decoders; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"],
                       capture_output=True, text=True)
print(check.stdout or check.stderr[-500:])
if check.returncode != 0:
    print("torchcodec does not work with this torch - removing it, LeRobot will decode with PyAV (slower)")
    subprocess.run(["pip", "uninstall", "-q", "-y", "torchcodec"], check=True)
"""),
    code("""
# 3. Hugging Face login from the HF_TOKEN secret (never typed into the notebook)
# If this cell seems stuck: Colab is waiting for you to allow the notebook to read the secret - click
# "Grant access" in the dialog (or switch on "Notebook access" for HF_TOKEN in the Secrets panel and run it again).
import os
from google.colab import userdata
print("reading the HF_TOKEN secret (allow access if Colab asks) ...", flush=True)
os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
from huggingface_hub import HfApi
me = HfApi().whoami()
print("logged in as", me["name"], "- orgs:", [o["name"] for o in me.get("orgs", [])])
assert "mobilab-udesc" in [o["name"] for o in me.get("orgs", [])], "this token's user is not in mobilab-udesc"
"""),
    code("""
# 4. Settings
DATASET = "mobilab-udesc/g1_box_into_box_sim_scripted_v3"
MODEL = "mobilab-udesc/act-g1-box-into-box-sim-v3"
STEPS = 100_000
SAVE_FREQ = 20_000
BATCH = 16
WORKERS = max(1, os.cpu_count())   # the CPUs decode the camera videos (free T4: 2, L4: more)
MAKE_PUBLIC = True                 # after the last checkpoint is up
PUBLIC_FLAG = "--public" if MAKE_PUBLIC else ""
"""),
    code("%%writefile train_act_hub.py\n" + SCRIPT),
    code("""
# 5. Train - and push each checkpoint as it is saved. Run all again after a disconnect: it resumes.
!python train_act_hub.py --dataset {DATASET} --model {MODEL} --steps {STEPS} --save-freq {SAVE_FREQ} --batch {BATCH} --workers {WORKERS} --job-name act-g1-box-into-box-sim-v3 {PUBLIC_FLAG}
"""),
]

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "L4"},
                                   "kernelspec": {"name": "python3", "display_name": "Python 3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
out = HERE / "train_act_colab.ipynb"
out.write_text(json.dumps(nb, indent=1))
print("wrote", out)
