# The Cost of Accuracy: Classical, Encoder, and LLM Text Classifiers Across Label Budgets

CS 7050 project, Tanner Witte.

For this project I compared how classical models, a fine-tuned encoder, and large language models
classify consumer-complaint narratives from the CFPB Consumer Complaint Database into 9 product
categories, and how each one's accuracy and cost change with the number of labeled examples. I
ran every experiment on the NRP Nautilus research cluster, in a JupyterHub notebook.

Every method uses the same frozen 20k test set and the same nested training sets
(100 / 500 / 2,000 / 10,000 / 50,000; QLoRA stops at 10,000), each with three seeds. Every run
logs macro-F1, training time, peak VRAM and inference throughput to `results/runs_<arm>.jsonl`.
The LLM methods are tested on a fixed, stratified 2,000-complaint slice of the test set, and the
analysis compares every method on that same slice (see "Changes from the proposal" below).

| Method | Script | Hardware |
|---|---|---|
| TF-IDF + logistic regression | `src/classical.py` | CPU |
| SVD-reduced TF-IDF + LightGBM | `src/classical.py` | CPU |
| DeBERTa-v3-base fine-tuning | `src/encoder.py` | 1 GPU |
| Zero- and few-shot Qwen2.5-3B-Instruct (4-bit) | `src/prompting.py` | 1 GPU |
| QLoRA Qwen2.5-0.5B-Instruct, learning curve + settings comparison | `src/qlora.py` | 1 GPU |
| Figures, tables, McNemar tests, error analysis | `src/analyze.py` | CPU |

## Results

The `results/` folder holds the outputs of all 68 runs: per-run logs (`runs_*.jsonl`), test
predictions (`preds/`), dataset statistics (`stats.json`), and the figures, tables and
significance tests in `results/analysis/`.

Macro-F1 on the 2,000-complaint test slice (mean ± std over 3 seeds):

| Method | 100 | 500 | 2,000 | 10,000 | 50,000 |
|---|---|---|---|---|---|
| TF-IDF + LR | 0.198 ± 0.007 | 0.464 ± 0.015 | 0.629 ± 0.005 | 0.728 ± 0.009 | 0.754 ± 0.000 |
| SVD + LightGBM | 0.156 ± 0.014 | 0.358 ± 0.021 | 0.584 ± 0.007 | 0.671 ± 0.011 | 0.697 ± 0.002 |
| DeBERTa-v3-base | 0.263 ± 0.028 | 0.542 ± 0.030 | 0.622 ± 0.008 | 0.719 ± 0.004 | 0.746 ± 0.008 |
| QLoRA Qwen2.5-0.5B | 0.527 ± 0.028 | 0.642 ± 0.001 | 0.690 ± 0.004 | 0.739 ± 0.019 | not run |

Without fine-tuning: zero-shot Qwen2.5-3B scored 0.583, and few-shot (one example per class)
0.546 ± 0.011.

---

## How I ran it

I ran the project in five steps, in a notebook on NRP's JupyterHub
(https://jupyterhub-west.nrp-nautilus.io). Step 1 used a CPU-only server. Steps 2 and 3 ran on an
NVIDIA GTX 1080 Ti (11 GB) and Steps 4 and 5 on an NVIDIA TITAN Xp (12 GB), the GPUs the hub
assigned. `results/analysis/cost_table.md` lists the GPU behind every timing.

A few properties of the hub shaped the setup:

- The home folder is kept between sessions, so the data, results and Python environment lived
  there (`~/cs7050-data`, `~/cs7050-env`). Model downloads went to `/tmp/cs7050`, which is wiped
  whenever the server stops.
- The server shuts down an hour after the browser disconnects, so the scripts save each run the
  moment it finishes and skip finished runs when restarted. A step interrupted partway could be
  resumed by running the same cell again.

The cells below are the ones I ran, in order, so the whole project can be reproduced the same way.

### Setup

I uploaded the code as a zip (`README.md`, `requirements-*.txt` and `src/` at the top level) and
unpacked it in the notebook:
```python
import zipfile, pathlib
zipfile.ZipFile(pathlib.Path.home() / "cs7050-code.zip").extractall(pathlib.Path.home() / "cs7050-project")
print(sorted(p.name for p in (pathlib.Path.home() / "cs7050-project").iterdir()))
```

At the start of every session I ran this cell for the environment settings and a quick look at the
machine:
```python
import os, pathlib, shutil, subprocess
HOME = pathlib.Path.home()
def n_cpus():
    try:
        q, p = open("/sys/fs/cgroup/cpu.max").read().split()
        if q != "max":
            return max(1, int(q) // int(p))
    except Exception:
        pass
    return os.cpu_count()
os.environ.update({
    "CS7050_ROOT": str(HOME / "cs7050-data"),      # data + results (kept)
    "HF_HOME": "/tmp/cs7050/hf_cache",              # model downloads (temporary)
    "UV_CACHE_DIR": "/tmp/cs7050/uv_cache",
    "PATH": f"{HOME}/.local/bin:" + os.environ["PATH"],
    "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false",
    "MPLBACKEND": "Agg",                            # charts are saved as files
    "N_JOBS": str(n_cpus()),
})
os.makedirs("/tmp/cs7050", exist_ok=True)
os.makedirs(HOME / "cs7050-data" / "logs", exist_ok=True)
print("CPUs:", n_cpus())
for d in (str(HOME), "/tmp"):
    t, u, f = shutil.disk_usage(d)
    print(f"{d}: {f / 1e9:.0f} GB free of {t / 1e9:.0f} GB")
print(subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader",
                     shell=True, capture_output=True, text=True).stdout or "no GPU")
```

The Python environment was installed once, into the home folder, with this cell (it skips the
install when the environment already exists):
```python
%%bash
set -e
E=~/cs7050-env
if [ ! -x $E/bin/python ]; then
  pip install --user -q uv
  uv venv -q --python 3.11 $E
  uv pip install -q --python $E/bin/python torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
  uv pip install -q --python $E/bin/python -r ~/cs7050-project/requirements-cpu.txt -r ~/cs7050-project/requirements-gpu.txt setuptools
fi
$E/bin/python -c "import torch, sklearn, transformers; print('ready, torch', torch.__version__, 'cuda', torch.cuda.is_available())"
```

Each command below also wrote its output to a log in `~/cs7050-data/logs/`.

### Step 1: Data and classical baselines (CPU)

CFPB removed the complaint narratives from its live download in September 2026 (database
release 24), so I took the same records, narratives included, from CFPB's
[Consumer Complaint Database Narratives Archive](https://www.consumerfinance.gov/foia-requests/foia-electronic-reading-room/cfpb-consumer-complaint-database-narratives-archive/).
I downloaded the five archive files that cover 2023–2024 (about 0.4 GB):
```python
import urllib.request, os
base = "https://files.consumerfinance.gov/f/documents/"
names = ["CCDB_Export_4_November_2022_through_August_2023.zip",
         "CCDB_Export_5_September_2023_through_March_2024.zip",
         "CCDB_Export_6_April_2024_through_July_2024.zip",
         "CCDB_Export_7_August_2024_through_October_2024.zip",
         "CCDB_Export_8_November_2024_through_December_2024.zip"]
os.makedirs("/tmp/cs7050/archive", exist_ok=True)
for n in names:
    if not os.path.exists(f"/tmp/cs7050/archive/{n}"):
        urllib.request.urlretrieve(base + n, f"/tmp/cs7050/archive/{n}")
print("downloaded")
```
Then I built the dataset. This step maps Product names to labels, removes duplicates and
near-duplicates, draws the test set and training pool, and saves the dataset statistics (copied
into `results/stats.json` at the end):
```python
!cd ~/cs7050-project && ~/cs7050-env/bin/python -m src.data_prep --csv /tmp/cs7050/archive/CCDB_Export_*.zip 2>&1 | tee ~/cs7050-data/logs/data_prep.log
```
Then the two classical baselines, all sizes and seeds:
```python
!cd ~/cs7050-project && ~/cs7050-env/bin/python -m src.classical 2>&1 | tee -a ~/cs7050-data/logs/classical.log
```

### Step 2: DeBERTa (GPU)

DeBERTa-v3-base, all sizes and seeds, scored on the full test set:
```python
!cd ~/cs7050-project && ~/cs7050-env/bin/python -m src.encoder 2>&1 | tee -a ~/cs7050-data/logs/encoder.log
```

### Step 3: Prompting and a QLoRA check (GPU)

First, one short QLoRA run (n=100, seed 0) to check training, memory use and label decoding on
this GPU:
```python
!cd ~/cs7050-project && ~/cs7050-env/bin/python -m src.qlora --sizes 100 --seeds 0 2>&1 | tee -a ~/cs7050-data/logs/qlora.log
```
Then zero- and few-shot Qwen2.5-3B (4-bit) on the 2,000-complaint test slice:
```python
!cd ~/cs7050-project && ~/cs7050-env/bin/python -m src.prompting 2>&1 | tee -a ~/cs7050-data/logs/prompting.log
```

### Step 4: QLoRA learning curve (GPU)

Sizes 100 to 10,000 for all three seeds:
```python
!cd ~/cs7050-project && ~/cs7050-env/bin/python -m src.qlora --sizes 100 500 2000 10000 --seeds 0 1 2 2>&1 | tee -a ~/cs7050-data/logs/qlora.log
```

### Step 5: QLoRA settings comparison and analysis (GPU)

The settings comparison at n=500, seed 0. The default setting was already done in Step 4 and was
skipped. The script catches a failing setting and moves on; the 8-bit setting ran out of GPU
memory, and the other seven completed:
```python
!cd ~/cs7050-project && ~/cs7050-env/bin/python -m src.qlora --ablation --ablation-size 500 2>&1 | tee -a ~/cs7050-data/logs/qlora.log
```
Then the figures, tables and significance tests:
```python
!cd ~/cs7050-project && MPLBACKEND=Agg ~/cs7050-env/bin/python -m src.analyze 2>&1 | tee ~/cs7050-data/logs/analyze.log
```
Finally I packed the results into one zip and downloaded it. Its contents are the `results/`
folder of this repository:
```python
import shutil, pathlib
d = pathlib.Path.home() / "cs7050-data"
shutil.copy(d / "processed" / "stats.json", d / "results" / "stats.json")
print(shutil.make_archive(str(pathlib.Path.home() / "cs7050-results"), "zip", d, "results"))
```

---

## Changes from the proposal

The course JupyterHub provides Pascal-generation GPUs (GTX 1080 Ti, 11 GB, and TITAN Xp, 12 GB),
which have no native bf16 support and aren't supported by vLLM. Before the GPU steps I measured
what fits: DeBERTa-v3-base trains at about 31 complaints/s; Qwen2.5-1.5B QLoRA uses 10.6 of the
11 GB; Qwen2.5-3B QLoRA doesn't fit. So I scaled the LLM methods down:

- QLoRA uses Qwen2.5-0.5B-Instruct instead of 3B, and prompting uses Qwen2.5-3B-Instruct in 4-bit
  (Hugging Face transformers) instead of a 7–8B model served with vLLM.
- On GPUs without native bf16, the encoder and QLoRA compute in fp32.
- The LLM methods are scored on a fixed, stratified 2,000-complaint slice of the 20k test set
  (`config.LLM_TEST_SIZE`), because generating answers for all 20k complaints would have taken
  too long. The analysis re-scores every method on that slice, so all comparisons and McNemar
  tests use identical complaints. The classical and DeBERTa scores on the full test set are in
  `results/analysis/curve_table_full_test.md`.
- The first QLoRA run trained at about 1.4 complaints/s, which put the remaining QLoRA work at
  about 28 hours. I sped training up (see the QLoRA notes below), and also stopped
  QLoRA's learning curve at n=10,000 (a single n=50,000 run would have taken about 6 hours) and
  ran the QLoRA settings comparison at n=500 instead of 2,000. The per-class, confusion-matrix and
  error reports use each method's own largest training size.

## Implementation notes

- **Data source.** CFPB's Narratives Archive files 4–8 cover November 2022 to December 2024; I
  filtered them to complaints filed in 2023–2024.
- **Labels.** CFPB renamed some Product categories between 2023 and 2024, for example the two
  "Credit reporting ..." names and "Credit card or prepaid card". I merged names for the same
  product and kept the 9 largest products. The full mapping is in `results/stats.json`.
- **De-duplication.** XXXX redactions, digits and punctuation are stripped before an
  exact-duplicate pass. Near-duplicates are then found with MinHash LSH (word 5-shingles,
  Jaccard ≥ 0.8) on a 150k stratified candidate pool, before the 70k sample is drawn.
- **Nested training sets.** Sets are stratified and nested (each smaller set sits inside the
  larger ones), with a floor of 2 examples per class so the n=100 set contains every class. Each
  seed draws a different nested chain. n=50,000 is the whole training pool, so at that size the
  seeds differ only in model initialization.
- **Class imbalance.** TF-IDF+LR and LightGBM use balanced class weights. DeBERTa uses
  class-weighted cross-entropy.
- **Hyperparameters.** I fixed them in advance and never tuned them on the test set, since there's
  no validation set. The number of epochs shrinks as the training size grows; the schedule is in
  each script.
- **Truncation.** DeBERTa reads up to 256 tokens. QLoRA and prompting read up to 512 tokens of the
  complaint, and the settings comparison also tries 256 and 1,024.
- **QLoRA.**
  - Default setup: NF4 quantization with double quantization, LoRA rank 16 (alpha 32) on all
    attention and MLP projections, paged AdamW, learning rate 2e-4, effective batch size 16
    (micro-batch 8 × 2 accumulation steps; 4 × 4 for the 1,024-token setting).
  - The loss is computed on the label tokens only, and the vocabulary projection is applied only at
    those positions. This gives the same loss and gradients as the full projection at a fraction
    of the cost. Together with the larger micro-batch, training went from about 1.4 to 3.4
    complaints/s (about 10% of that gain comes from the TITAN Xp being faster than the 1080 Ti). The
    first run (n=100, seed 0) used micro-batch 2 × 8 with the full projection, before this change;
    the effective batch and loss are the same.
  - At test time, generation is limited to the nine label strings, so every prediction is a valid
    category.
  - The settings comparison changes one setting at a time at n=500 with seed 0:
    - rank 4, 8, 16, 32
    - adapters on attention-only vs. all projections
    - NF4 vs. FP4 vs. 8-bit quantization (8-bit ran out of memory on the 12 GB GPU)
    - 256, 512, or 1,024 tokens
- **Prompting.** Zero-shot uses no labels and runs once with greedy decoding. Few-shot uses one
  example per class, taken from each seed's n=100 set. Generation is limited to the label names
  with the same label trie as QLoRA.
- **Significance tests.** Exact McNemar tests on the shared 2,000-complaint test slice compare each
  pair of methods at each size and seed (Dietterich, 1998).
