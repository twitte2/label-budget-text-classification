# The Cost of Accuracy: Classical, Encoder, and LLM Text Classifiers Across Label Budgets

CS 7050 project, Tanner Witte. All code runs on the NRP Nautilus cluster, in a JupyterHub notebook.

Every arm uses the same frozen 20k test set and the same nested training sets
(100 / 500 / 2,000 / 10,000 / 50,000; QLoRA stops at 10,000) for three seeds, and logs macro-F1, training time,
peak VRAM and inference throughput to `results/runs_<arm>.jsonl`. The LLM arms are tested on a
fixed, stratified 2,000-complaint slice of that test set, and the analysis compares every method
on that same slice (see "GPU constraints" below).

| Arm | Script | Hardware |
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

No fine-tuning: zero-shot Qwen2.5-3B 0.583; few-shot (one example per class) 0.546 ± 0.011.

---

## Running on NRP JupyterHub

Everything runs in a notebook on NRP's JupyterHub: you paste each cell below into a notebook
cell and run it. Facts from the NRP docs that shape these steps:

- Your home folder (`~`) is kept between visits (21 GB on this account). The data, results and
  the main Python environment live there (`~/cs7050-data`, `~/cs7050-env`). Model downloads are
  too big, so they go in `/tmp/cs7050`, which is wiped whenever the notebook stops and refilled
  automatically when needed.
- **The notebook shuts down 1 hour after you close the browser tab.** Keep the tab open while a
  step runs.
- Every run is saved the moment it finishes, and a rerun skips runs already saved. If a step
  doesn't finish in one visit, run the same cell again next time and it continues.

### Once: start a notebook and upload the code

1. Go to https://jupyterhub-west.nrp-nautilus.io and sign in with your KSU login.
2. Pick the hardware. Step 1 needs no GPU ("CPU only"). Steps 2–5 need **"GPU — 1× standard"**.
   On this hub that is an NVIDIA GTX 1080 Ti (11 GB), which the GPU steps are sized for.
3. Make `cs7050-code.zip`: a zip of this repository's `README.md`, `requirements-*.txt` and
   `src/`, with those at the top level of the zip (not inside a folder). In JupyterLab, upload it
   with the upload button (arrow icon above the file list), then open a new notebook (Python 3).

### Every visit: cells A and B

**Cell A** (first visit only, and again whenever you upload a new zip): unpack the code.
```python
import zipfile, pathlib
zipfile.ZipFile(pathlib.Path.home() / "cs7050-code.zip").extractall(pathlib.Path.home() / "cs7050-project")
print(sorted(p.name for p in (pathlib.Path.home() / "cs7050-project").iterdir()))
```

**Cell B** (every visit): settings, a quick look at the machine, and the Python environment.
The environment is installed only the first time (20–40 minutes, and the cell shows no output
while it works); after that this cell takes seconds.
Run both parts.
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

Each command below also writes its output to `~/cs7050-data/logs/`.

---

### Step 1: Data and classical baselines (no GPU)

CFPB removed the complaint narratives from its live download in September 2026 (database
release 24). The same records, narratives included, are in CFPB's
[Consumer Complaint Database Narratives Archive](https://www.consumerfinance.gov/foia-requests/foia-electronic-reading-room/cfpb-consumer-complaint-database-narratives-archive/).
Download the five archive files that cover 2023–2024 to temporary space (about 0.4 GB):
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
Build the dataset. The output shows the Product-to-label mapping, the duplicates and
near-duplicates removed, and the class counts (also saved to `~/cs7050-data/processed/stats.json`):
```python
!cd ~/cs7050-project && ~/cs7050-env/bin/python -m src.data_prep --csv /tmp/cs7050/archive/CCDB_Export_*.zip 2>&1 | tee ~/cs7050-data/logs/data_prep.log
```
TF-IDF + logistic regression and SVD + LightGBM, all sizes and seeds:
```python
!cd ~/cs7050-project && ~/cs7050-env/bin/python -m src.classical 2>&1 | tee -a ~/cs7050-data/logs/classical.log
```

### Step 2: DeBERTa (GPU, about 4–5 hours)

DeBERTa-v3-base, all sizes and seeds, scored on the full test set:
```python
!cd ~/cs7050-project && ~/cs7050-env/bin/python -m src.encoder 2>&1 | tee -a ~/cs7050-data/logs/encoder.log
```

### Step 3: Prompting and a QLoRA check (GPU, about 3–5 hours)

One short QLoRA run (n=100, seed 0) to check training, memory and label decoding. It should end
with a `[qlora__default__n100__s0] macro-F1=...` line:
```python
!cd ~/cs7050-project && ~/cs7050-env/bin/python -m src.qlora --sizes 100 --seeds 0 2>&1 | tee -a ~/cs7050-data/logs/qlora.log
```
Zero- and few-shot Qwen2.5-3B (4-bit), on the 2,000-complaint test slice:
```python
!cd ~/cs7050-project && ~/cs7050-env/bin/python -m src.prompting 2>&1 | tee -a ~/cs7050-data/logs/prompting.log
```

### Step 4: QLoRA learning curve (GPU, about 6–7 hours)

Sizes 100 to 10,000 for all three seeds. QLoRA isn't run at 50,000 on this GPU (it would take
about 6 hours for that one run); see "GPU constraints" below.
```python
!cd ~/cs7050-project && ~/cs7050-env/bin/python -m src.qlora --sizes 100 500 2000 10000 --seeds 0 1 2 2>&1 | tee -a ~/cs7050-data/logs/qlora.log
```

### Step 5: QLoRA settings comparison, analysis, and results (GPU, about 2–3 hours)

Settings comparison at n=500, seed 0 (the default setting is already done and is skipped).
A setting that fails, for example because 8-bit isn't supported on this GPU, prints `FAILED`
and the rest continue:
```python
!cd ~/cs7050-project && ~/cs7050-env/bin/python -m src.qlora --ablation --ablation-size 500 2>&1 | tee -a ~/cs7050-data/logs/qlora.log
```
Figures, tables and significance tests:
```python
!cd ~/cs7050-project && MPLBACKEND=Agg ~/cs7050-env/bin/python -m src.analyze 2>&1 | tee ~/cs7050-data/logs/analyze.log
```
Pack the results into one file, then download `cs7050-results.zip` from the file list
(right-click → Download). The figures and tables are in `results/analysis/`.
```python
import shutil, pathlib
d = pathlib.Path.home() / "cs7050-data"
shutil.copy(d / "processed" / "stats.json", d / "results" / "stats.json")
print(shutil.make_archive(str(pathlib.Path.home() / "cs7050-results"), "zip", d, "results"))
```

---

### Checking progress

How many runs each method has finished:
```python
!wc -l ~/cs7050-data/results/runs_*.jsonl
```

| File | Lines when done |
|---|---|
| `runs_tfidf_lr.jsonl`, `runs_svd_lgbm.jsonl` | 15 each (Step 1) |
| `runs_deberta.jsonl` | 15 (Step 2) |
| `runs_zeroshot.jsonl` / `runs_fewshot.jsonl` | 1 / 3 (Step 3) |
| `runs_qlora.jsonl` | 1 after Step 3, 12 after Step 4, up to 20 after Step 5 |

- **GPU type.** `cost_table.md` lists the GPU each method actually ran on.
- **Llama fallback.** If Qwen2.5-0.5B trains poorly, add `--model meta-llama/Llama-3.2-1B-Instruct` to the QLoRA commands. Llama is a gated model, so you'd also need to accept its license on Hugging Face and set `HF_TOKEN` in Cell B.

---

## Implementation notes

- **GPU constraints.** The course JupyterHub provides an NVIDIA GTX 1080 Ti (11 GB, no native bf16, not supported by vLLM). Measured on it: DeBERTa-v3-base trains at about 31 complaints/s; QLoRA Qwen2.5-0.5B trained at about 1.4/s on the real prompts (about 600 tokens) with micro-batch 2 and the full vocabulary projection, and predicts about 9.5/s; Qwen2.5-1.5B QLoRA uses 10.6 of the 11 GB; Qwen2.5-3B QLoRA does not fit. So, compared with the proposal:
  - QLoRA uses Qwen2.5-0.5B-Instruct instead of 3B, and prompting uses Qwen2.5-3B-Instruct in 4-bit (Hugging Face transformers) instead of a 7–8B model with vLLM.
  - On GPUs without native bf16 the GPU arms compute in fp32 (encoder and QLoRA compute dtype).
  - The LLM arms are scored on a fixed, stratified 2,000-complaint slice of the 20k test set (`config.LLM_TEST_SIZE`). The analysis re-scores every method on that slice so all comparisons and McNemar tests use identical complaints; classical and DeBERTa full-test scores are in `curve_table_full_test.md`.
  - QLoRA's learning curve stops at n=10,000 (a single n=50,000 run would take about 6 hours), and the QLoRA settings comparison is at n=500 instead of 2,000. The per-class, confusion-matrix and error reports use each method's own largest training size.
- **Data source.** CFPB removed consumer narratives from the live Consumer Complaint Database in September 2026 (release 24). The narratives come from CFPB's official Narratives Archive (FOIA electronic reading room), files 4–8, which cover November 2022 to December 2024 and are filtered to 2023–2024 as before.

- **Labels.** CFPB renamed some Product categories between 2023 and 2024, for example the two "Credit reporting ..." names and "Credit card or prepaid card". Names for the same product are merged, and the 9 largest products are kept. The full mapping is in `stats.json`.
- **De-duplication.** XXXX redactions, digits and punctuation are stripped before an exact-duplicate pass. Near-duplicates are then found with MinHash LSH (word 5-shingles, Jaccard ≥ 0.8) on a 150k stratified candidate pool, before the 70k sample is drawn.
- **Nested training sets.** Sets are stratified and nested (each smaller set sits inside the larger ones), with a floor of 2 examples per class so the n=100 set contains every class. Each seed draws a different nested chain. n=50,000 is the whole training pool, so at that size the seeds differ only in model initialization.
- **Class imbalance.** TF-IDF+LR and LightGBM use balanced class weights. DeBERTa uses class-weighted cross-entropy.
- **Hyperparameters.** They're fixed in advance and never tuned on the test set, because there's no validation set. The number of epochs shrinks as the training size grows; the schedule is in each script.
- **Truncation.** DeBERTa reads up to 256 tokens. QLoRA and prompting read up to 512 tokens of the complaint, and the settings comparison also tries 256 and 1,024.
- **QLoRA.**
  - Default setup: NF4 quantization with double quantization, LoRA rank 16 (alpha 32) on all attention and MLP projections, paged AdamW, learning rate 2e-4, effective batch size 16 (micro-batch 8 × 2 accumulation steps; 4 × 4 for the 1,024-token setting). The loss is computed on the label tokens only, and the vocabulary projection is applied only at those positions, which gives the same loss and gradients as the full projection at a fraction of the cost. The first run (n=100, seed 0) used micro-batch 2 × 8 before this speed-up; the effective batch and loss are the same.
  - At test time, generation is limited to the nine label strings, so every prediction is a valid category.
  - The settings comparison changes one setting at a time at n=500 with seed 0:
    - rank 4, 8, 16, 32
    - adapters on attention-only vs. all projections
    - NF4 vs. FP4 vs. 8-bit quantization
    - 256, 512, or 1,024 tokens
- **Prompting.** Zero-shot uses no labels and runs once with greedy decoding. Few-shot uses one example per class, taken from each seed's n=100 set. Generation is limited to the label names with the same label trie as the QLoRA arm.
- **Significance tests.** Exact McNemar tests on the shared 2,000-complaint test slice compare each pair of methods at each size and seed (Dietterich, 1998).
