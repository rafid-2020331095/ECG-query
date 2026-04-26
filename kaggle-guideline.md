# Q-HEART: Kaggle Setup & Run Guideline

> This guide is exclusively for running Q-HEART on **Kaggle Notebooks** without a local GPU.

## Table of Contents
1. [Kaggle Environment Overview](#1-kaggle-environment-overview)
2. [Create & Configure the Notebook](#2-create--configure-the-notebook)
3. [Cell 1 — Verify GPU](#3-cell-1--verify-gpu)
4. [Cell 2 — Install Missing Packages](#4-cell-2--install-missing-packages)
5. [Cell 3 — Clone Q-HEART Repository](#5-cell-3--clone-q-heart-repository)
6. [Cell 4 — Set Up API Tokens (HuggingFace & WandB)](#6-cell-4--set-up-api-tokens-huggingface--wandb)
7. [Cell 5 — Download ECG Encoder Checkpoint](#7-cell-5--download-ecg-encoder-checkpoint)
8. [Cell 6 — Upload & Link Datasets on Kaggle](#8-cell-6--upload--link-datasets-on-kaggle)
9. [Cell 7 — Preprocess PTB-XL to .mat Format](#9-cell-7--preprocess-ptb-xl-to-mat-format)
10. [Cell 8 — Download ECG-QA Manifest Files](#10-cell-8--download-ecg-qa-manifest-files)
11. [Cell 9 — Fix Hardcoded Paths in main.py](#11-cell-9--fix-hardcoded-paths-in-mainpy)
12. [Cell 10 — Build FAISS Retrieval Index](#12-cell-10--build-faiss-retrieval-index)
13. [Cell 11 — Run Training](#13-cell-11--run-training)
14. [Cell 12 — Run Evaluation](#14-cell-12--run-evaluation)
15. [Cell 13 — Save Outputs Before Session Ends](#15-cell-13--save-outputs-before-session-ends)
16. [Kaggle Limits & Tips](#16-kaggle-limits--tips)
17. [Common Kaggle-Specific Issues](#17-common-kaggle-specific-issues)

---

## 1. Kaggle Environment Overview

| Item | Kaggle Free Tier |
|---|---|
| GPU | Tesla T4 (16 GB VRAM) or P100 (16 GB VRAM) |
| RAM | ~13 GB |
| Disk (working) | ~20 GB at `/kaggle/working/` |
| Disk (input datasets) | ~100 GB at `/kaggle/input/` (read-only) |
| Session limit | **12 hours** with GPU enabled |
| Python | 3.10 |
| CUDA | 11.x / 12.x (pre-configured) |
| Internet | Must be manually **enabled** in settings |

### Key Kaggle Paths
| Purpose | Path |
|---|---|
| Your code & outputs | `/kaggle/working/` |
| Attached datasets (read-only) | `/kaggle/input/<dataset-slug>/` |
| Temporary files | `/tmp/` |

> **Important:** Files in `/kaggle/working/` persist as your notebook output. Everything else is lost when the session ends.

---

## 2. Create & Configure the Notebook

### Step 1 — Create a new notebook
1. Go to https://www.kaggle.com → **Code** → **New Notebook**

### Step 2 — Enable GPU
1. Click **⋮ (three dots)** or **Settings** (right panel)
2. Under **Accelerator** → select **GPU T4 x1** (free) or **P100**
3. Click **Save**

### Step 3 — Enable Internet Access
1. In the same **Settings** panel
2. Under **Internet** → toggle **ON**
3. Click **Save**

> Without internet, you cannot clone GitHub repos, download models from HuggingFace, or install packages.

### Step 4 — Set Notebook type to "Code"
Make sure your notebook is in **Code** mode (not Script), so you can run cells interactively.

---

## 3. Cell 1 — Verify GPU

Paste this into your first notebook cell and run it:

```python
import torch
print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None")
print("VRAM:", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1), "GB")
```

**Expected output:**
```
PyTorch version: 2.x.x
CUDA available: True
GPU: Tesla T4
VRAM: 15.8 GB
```

If `CUDA available: False`, go back to Settings and confirm the GPU accelerator is selected.

---

## 4. Cell 2 — Install Missing Packages

Most packages are pre-installed on Kaggle. Only install what is missing:

```python
# Install FAISS (CPU version is most stable on Kaggle)
!pip install faiss-cpu -q

# Install remaining packages not pre-installed
!pip install omegaconf==2.3.0 -q
!pip install peft==0.13.2 -q
!pip install bitsandbytes==0.44.1 -q
!pip install evaluate==0.4.3 -q
!pip install bert_score==0.3.13 -q
!pip install rouge_score==0.1.2 -q
!pip install einops==0.8.1 -q
!pip install accelerate==1.0.1 -q
!pip install wfdb -q          # Needed to read PTB-XL raw signals
!pip install nltk -q

# Download required NLTK data
import nltk
nltk.download('punkt')
nltk.download('punkt_tab')
```

> **Note:** `transformers`, `torch`, `numpy`, `pandas`, `scipy`, `h5py`, `wandb`, and `tqdm` are **pre-installed** on Kaggle — no need to reinstall them.

---

## 5. Cell 3 — Clone Q-HEART Repository

```python
import os

# Clone into the working directory
!git clone https://github.com/manhph2211/Q-HEART.git /kaggle/working/Q-HEART

# Set working directory for all subsequent cells
os.chdir('/kaggle/working/Q-HEART')
print("Working directory:", os.getcwd())
print("Files:", os.listdir('.'))
```

Create the required subdirectories:

```python
os.makedirs('data/manifest/ptbxl_ecg_qa', exist_ok=True)
os.makedirs('data/manifest/mimic_ecg_qa', exist_ok=True)
os.makedirs('data/raw', exist_ok=True)
os.makedirs('ckpts', exist_ok=True)
print("Directories created.")
```

---

## 6. Cell 4 — Set Up API Tokens (HuggingFace & WandB)

### Store secrets in Kaggle (do this BEFORE running the notebook)

1. Go to your Kaggle **Account** → **Settings** → **API** section → **Add-ons** / **Secrets**  
   Or use the **Notebook Settings** panel → **Add-ons** → **Secrets**
2. Add the following secrets:

| Secret Name | Value |
|---|---|
| `HF_TOKEN` | Your HuggingFace access token (from https://huggingface.co/settings/tokens) |
| `WANDB_API_KEY` | Your WandB API key (from https://wandb.ai/settings) |

### Load secrets inside the notebook

```python
from kaggle_secrets import UserSecretsClient

secrets = UserSecretsClient()

# HuggingFace token (required for Llama models — they are gated)
hf_token = secrets.get_secret("HF_TOKEN")
import os
os.environ["HF_TOKEN"] = hf_token

from huggingface_hub import login
login(token=hf_token)
print("HuggingFace login successful.")

# WandB (optional — for training logs)
wandb_key = secrets.get_secret("WANDB_API_KEY")
os.environ["WANDB_API_KEY"] = wandb_key
import wandb
wandb.login(key=wandb_key)
print("WandB login successful.")
```

> **HuggingFace token is mandatory** if you use `meta-llama/Llama-3.2-1B-Instruct` — you must also request access to the model at https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct  
>
> **To skip WandB logging entirely**, add this instead:
> ```python
> os.environ["WANDB_DISABLED"] = "true"
> ```

---

## 7. Cell 5 — Download ECG Encoder Checkpoint

```python
from huggingface_hub import hf_hub_download

checkpoint_path = hf_hub_download(
    repo_id="Manhph2211/Q-HEART",
    filename="Add_12Enc.pt",
    local_dir="/kaggle/working/Q-HEART/ckpts/"
)
print("ECG encoder checkpoint saved to:", checkpoint_path)
```

Verify it loads correctly:

```python
import sys
sys.path.insert(0, '/kaggle/working/Q-HEART')
import os
os.chdir('/kaggle/working/Q-HEART')

from models.ecg_encoder.ecg_encoder import get_model
ecg_encoder = get_model("ckpts/Add_12Enc.pt")
print("ECG encoder loaded successfully!")
```

---

## 8. Cell 6 — Upload & Link Datasets on Kaggle

You need **PTB-XL** (ECG signals) and **ECG-QA** (manifest TSV files). MIMIC-IV-ECG is only needed if you want to build the FAISS retrieval index yourself.

### Option A — Use PTB-XL from an existing Kaggle Dataset

1. Search on Kaggle Datasets: https://www.kaggle.com/datasets?search=ptb-xl
2. Find a dataset like **"PTB-XL ECG Dataset"** (e.g., `khyeh0719/ptb-xl-dataset`)
3. In your notebook → **Settings** → **Add Data** → search and add it
4. It will appear at `/kaggle/input/ptb-xl-dataset/` (or similar slug)

List what's inside to confirm:
```python
import os
ptbxl_root = "/kaggle/input/ptb-xl-dataset"   # adjust slug if different
print(os.listdir(ptbxl_root))
```

### Option B — Upload PTB-XL manually
If the public dataset is unavailable or incomplete:
1. Download PTB-XL from https://physionet.org/content/ptb-xl/1.0.3/ (free, requires account)
2. Compress and upload as a **Kaggle Dataset**: Kaggle → Datasets → New Dataset → Upload ZIP
3. Add it to your notebook via **Add Data**

### Option C — Upload MIMIC-IV-ECG (for FAISS index only)
- MIMIC-IV-ECG requires **PhysioNet credentialed access** — not publicly shareable
- If you have access: download locally → compress → upload as a private Kaggle Dataset
- Add it to your notebook via **Add Data** → **Your Datasets**

---

## 9. Cell 7 — Preprocess PTB-XL to .mat Format

The code expects `.mat` files with an ECG array stored under the key `feats` with shape `(12, 5000)`. PTB-XL comes in WFDB format (`.dat` + `.hea` files), so you must convert it.

```python
import wfdb
import scipy.io as sio
import numpy as np
import os
from tqdm import tqdm

# Adjust these paths to match where your PTB-XL data is
PTBXL_INPUT_DIR = "/kaggle/input/ptb-xl-dataset/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3/records500"
OUTPUT_DIR = "/kaggle/working/Q-HEART/data/ptbxl_processed"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Walk through all sub-folders and convert each record
converted = 0
errors = 0

for root, dirs, files in os.walk(PTBXL_INPUT_DIR):
    for fname in tqdm(files):
        if fname.endswith('.hea'):
            record_name = fname.replace('.hea', '')
            record_path = os.path.join(root, record_name)
            ecg_id = record_name  # e.g., "00001_lr"

            try:
                record = wfdb.rdrecord(record_path)
                signal = record.p_signal.T  # shape: (12, num_samples)

                # Resample or crop/pad to exactly 5000 samples
                target_len = 5000
                if signal.shape[1] >= target_len:
                    signal = signal[:, :target_len]
                else:
                    pad = np.zeros((12, target_len - signal.shape[1]))
                    signal = np.concatenate([signal, pad], axis=1)

                # Extract numeric ecg_id from filename (e.g. "00001_lr" -> 1)
                numeric_id = int(record_name.split('_')[0])
                out_path = os.path.join(OUTPUT_DIR, f"{numeric_id}.mat")

                sio.savemat(out_path, {"feats": signal.astype(np.float32)})
                converted += 1
            except Exception as e:
                errors += 1

print(f"Converted: {converted} | Errors: {errors}")
print(f"Saved .mat files to: {OUTPUT_DIR}")
```

> **Tip:** PTB-XL has two sampling rates (100 Hz in `records100/`, 500 Hz in `records500/`). Use `records500/` as the model expects 5000 samples (500 Hz × 10 seconds).

---

## 10. Cell 8 — Download ECG-QA Manifest Files

The ECG-QA TSV manifest files (train/val/test splits with questions and answers) come from the ECG-QA GitHub repo:

```python
import os

manifest_ptbxl = "/kaggle/working/Q-HEART/data/manifest/ptbxl_ecg_qa"
os.makedirs(manifest_ptbxl, exist_ok=True)

# Clone the ECG-QA repository to get the manifest TSV files
!git clone https://github.com/Jwoo5/ecg-qa.git /kaggle/working/ecg-qa-repo

# Copy the PTB-XL QA splits into your manifest folder
!cp /kaggle/working/ecg-qa-repo/ecgqa/ptbxl/train*.tsv {manifest_ptbxl}/
!cp /kaggle/working/ecg-qa-repo/ecgqa/ptbxl/valid*.tsv {manifest_ptbxl}/
!cp /kaggle/working/ecg-qa-repo/ecgqa/ptbxl/test*.tsv  {manifest_ptbxl}/

print("Manifest files:")
print(os.listdir(manifest_ptbxl))
```

> The manifest files from ECG-QA may be named `train_qa.tsv`, `valid_qa.tsv`, `test_qa.tsv`.  
> After the retrieval step (Cell 10), they become `train_qa_with_new_context.tsv` etc. — which is what `main.py` expects.  
> If you skip FAISS retrieval, rename them manually and add a dummy `context` column:

```python
import pandas as pd

for split in ['train_qa', 'valid_qa', 'test_qa']:
    tsv_path = f"{manifest_ptbxl}/{split}.tsv"
    if os.path.exists(tsv_path):
        df = pd.read_csv(tsv_path, sep='\t')
        if 'context' not in df.columns:
            df['context'] = 'no context available'
        out_name = split.replace('_qa', '_qa_with_new_context') if 'train' in split or 'valid' in split else split.replace('_qa', '_qa_with_context')
        out_path = f"{manifest_ptbxl}/{out_name}.tsv"
        df.to_csv(out_path, sep='\t', index=False)
        print(f"Saved: {out_path}")
```

---

## 11. Cell 9 — Fix Hardcoded Paths in main.py

The original `main.py` has server-specific hardcoded paths that must be patched:

```python
main_py_path = "/kaggle/working/Q-HEART/main.py"

with open(main_py_path, 'r') as f:
    content = f.read()

# Replace the PTB-XL hardcoded path
content = content.replace(
    '"/workspace/ecg_foundation_model/data/downstream/ptbxl/processed_qa_data"',
    '"/kaggle/working/Q-HEART/data/ptbxl_processed"'
)

# Replace the MIMIC hardcoded path
content = content.replace(
    '"/workspace/ecg_foundation_model/data/processed_data"',
    '"/kaggle/working/Q-HEART/data/mimic_processed"'
)

with open(main_py_path, 'w') as f:
    f.write(content)

print("Paths patched in main.py")

# Verify the patch
!grep -n "dataset_path" /kaggle/working/Q-HEART/main.py
```

---

## 12. Cell 10 — Build FAISS Retrieval Index

> **Skip this step** if you don't have MIMIC-IV-ECG data. The model will use dummy context from Cell 8 instead, which still allows training/evaluation — just without retrieved clinical reports.

### If you have MIMIC-IV-ECG data:

First, preprocess your MIMIC `.mat` files to the correct format (each must have both `feats` and `text` keys). Then:

```python
# Edit retrieve.py to update the MIMIC path
retrieve_py = "/kaggle/working/Q-HEART/retrieve.py"
with open(retrieve_py, 'r') as f:
    code = f.read()

# Replace the hardcoded MIMIC path
code = code.replace(
    '"/workspace/ecg_foundation_model/data/processed_data"',
    '"/kaggle/working/Q-HEART/data/mimic_processed"'
)
with open(retrieve_py, 'w') as f:
    f.write(code)
print("retrieve.py patched.")
```

Build the index:
```python
os.chdir('/kaggle/working/Q-HEART')
!python -c "
from retrieve import faiss_write
from models.ecg_encoder.ecg_encoder import get_model

ecg_encoder = get_model('ckpts/Add_12Enc.pt')
for p in ecg_encoder.parameters():
    p.requires_grad = False
ecg_encoder.eval()

faiss_write(ecg_encoder, '/kaggle/working/Q-HEART/data/mimic_processed')
"
```

Run retrieval over the QA TSV files to add context column:
```python
os.chdir('/kaggle/working/Q-HEART')
!python retrieve.py
```

---

## 13. Cell 11 — Run Training

> Ensure you are in the Q-HEART directory before running:
> ```python
> os.chdir('/kaggle/working/Q-HEART')
> ```

### Recommended training command for Kaggle T4 GPU

```python
os.chdir('/kaggle/working/Q-HEART')

!python main.py \
    --model_type meta-llama/Llama-3.2-1B-Instruct \
    --setting lora \
    --mapping_type Transformer \
    --ecg_encoder_path ckpts/Add_12Enc.pt \
    --finetune_dataset_path ptbxl \
    --evaluate_dataset_path ptbxl \
    --batch_size 8 \
    --epochs 3 \
    --lr 5e-5 \
    --prefix_length 12 \
    --clip_length 12 \
    --add_context True \
    --add_options True \
    --freeze_ecg_encoder False \
    --logging_step 100 \
    --validation_step 200 \
    --out_dir ckpts/kaggle_run
```

### If you hit CUDA out-of-memory (OOM):

Reduce batch size further or enable 4-bit quantization by editing `models/models.py`:

```python
models_py = "/kaggle/working/Q-HEART/models/models.py"
with open(models_py, 'r') as f:
    code = f.read()

# Comment out the simple from_pretrained and enable 4-bit quantization
code = code.replace(
    'self.llm = AutoModelForCausalLM.from_pretrained(self.llm_type)',
    '# self.llm = AutoModelForCausalLM.from_pretrained(self.llm_type)'
)
code = code.replace(
    '# self.llm = AutoModelForCausalLM.from_pretrained(self.llm_type,\n        #     quantization_config=quantization_config, device_map="auto",\n        #     torch_dtype="auto", trust_remote_code=True,  attn_implementation=\'eager\')',
    'self.llm = AutoModelForCausalLM.from_pretrained(self.llm_type,\n            quantization_config=quantization_config, device_map="auto",\n            torch_dtype="auto", trust_remote_code=True,  attn_implementation=\'eager\')'
)
with open(models_py, 'w') as f:
    f.write(code)
print("4-bit quantization enabled.")
```

### Alternative lighter LLM (if Llama access is unavailable)

Replace `--model_type` with a non-gated model:
```python
# No HuggingFace approval needed:
--model_type gpt2-xl
# or
--model_type microsoft/phi-2
```

### Monitor GPU memory during training

```python
# Run this in a separate cell while training is happening
!nvidia-smi
```

---

## 14. Cell 12 — Run Evaluation

After training finishes, copy the best checkpoint to the expected path:

```python
import glob
import shutil

# Find the best checkpoint folder (HuggingFace Trainer saves them as checkpoint-XXXX)
ckpt_dir = "/kaggle/working/Q-HEART/ckpts/kaggle_run"
checkpoints = sorted(glob.glob(f"{ckpt_dir}/checkpoint-*"))
print("Available checkpoints:", checkpoints)

# Use the latest checkpoint
best_ckpt = checkpoints[-1]
print("Using checkpoint:", best_ckpt)

# Copy to expected path
shutil.copy(
    os.path.join(best_ckpt, "pytorch_model.bin"),
    "/kaggle/working/Q-HEART/ckpts/sample.bin"
)
print("Copied to ckpts/sample.bin")
```

Run evaluation:

```python
os.chdir('/kaggle/working/Q-HEART')

!python main.py \
    --eval \
    --model_type meta-llama/Llama-3.2-1B-Instruct \
    --setting lora \
    --mapping_type Transformer \
    --ecg_encoder_path ckpts/Add_12Enc.pt \
    --evaluate_dataset_path ptbxl \
    --max_new_tokens 50 \
    --verbose
```

---

## 15. Cell 13 — Save Outputs Before Session Ends

> **Critical:** Kaggle sessions end after 12 hours. All files in `/kaggle/working/` are saved as notebook outputs — but you must explicitly save large files to avoid losing them.

### Save checkpoints to a Kaggle Dataset (persistent storage)

```python
# Compress your checkpoints
!tar -czf /kaggle/working/qheart_checkpoints.tar.gz /kaggle/working/Q-HEART/ckpts/

print("Checkpoints compressed.")
print("File size:", os.path.getsize('/kaggle/working/qheart_checkpoints.tar.gz') / 1e6, "MB")
```

Then go to **Output** section of your notebook → **Add to Dataset** to save it permanently.

### Or push to HuggingFace Hub

```python
from huggingface_hub import HfApi

api = HfApi()
api.upload_folder(
    folder_path="/kaggle/working/Q-HEART/ckpts/kaggle_run",
    repo_id="your-hf-username/qheart-finetuned",
    repo_type="model",
    token=hf_token
)
print("Checkpoint pushed to HuggingFace Hub.")
```

---

## 16. Kaggle Limits & Tips

| Limit | Value | Tip |
|---|---|---|
| Session with GPU | 12 hours | Save checkpoints often (`--validation_step 200`) |
| Working disk | ~20 GB | Store large datasets in `/kaggle/input/` (not working dir) |
| Weekly GPU quota | ~30 hours | Use `--epochs 3` for initial experiments |
| Max output size | 20 GB | Compress checkpoints before saving |

### Tips for efficient Kaggle usage

- **Split the notebook** into a preprocessing notebook and a training notebook to avoid re-running slow steps.
- **Use `--batch_size 4` or `8`** on T4 to avoid OOM. The default `32` is too large for 16 GB VRAM without 4-bit quantization.
- **Enable `--freeze_ecg_encoder True`** to reduce memory usage and speed up training when the ECG encoder is already well-trained.
- **Set `--validation_step 100`** so checkpoints are saved frequently — critical given the 12-hour limit.
- **Use `gpt2-xl` first** to validate your pipeline before switching to Llama (no gated access needed, loads faster).
- **Cache HuggingFace models** — after the first download, models are cached in `~/.cache/huggingface/`. They persist across sessions if saved to `/kaggle/working/`.

Pre-cache the LLM to avoid re-downloading each session:
```python
# Download and cache the LLM once at the start
from transformers import AutoModelForCausalLM, AutoTokenizer
model_name = "meta-llama/Llama-3.2-1B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_name, token=hf_token)
_ = AutoModelForCausalLM.from_pretrained(model_name, token=hf_token)
print("LLM cached.")
```

---

## 17. Common Kaggle-Specific Issues

### Issue: `ModuleNotFoundError: No module named 'faiss'`
**Fix:** Re-run Cell 2:
```bash
!pip install faiss-cpu -q
```

### Issue: `OSError: We couldn't connect to 'https://huggingface.co'`
**Fix:** Internet is disabled. Go to **Settings** → **Internet** → **ON** → Save.

### Issue: `403 Forbidden` when downloading Llama from HuggingFace
**Fix:** You must:
1. Visit https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct and **accept the license**
2. Use a valid HF token with `read` permissions
3. Re-run Cell 4 with the correct token

### Issue: `CUDA out of memory` during training
**Fix options (in order of aggressiveness):**
```python
# Option 1: Reduce batch size
--batch_size 4

# Option 2: Freeze ECG encoder
--freeze_ecg_encoder True

# Option 3: Enable 4-bit quantization (edit models/models.py as shown in Cell 11)

# Option 4: Use a smaller model
--model_type gpt2-xl
```

### Issue: `FileNotFoundError: data/manifest/ptbxl_ecg_qa/train_qa_with_new_context.tsv`
**Fix:** The manifest file names must match exactly. Check what files exist:
```python
import os
print(os.listdir('/kaggle/working/Q-HEART/data/manifest/ptbxl_ecg_qa/'))
```
Then either rename files or re-run Cell 8 to generate the `_with_new_context` versions.

### Issue: `KeyError: feats` when loading .mat files
**Fix:** Your preprocessed `.mat` files must store the ECG array under exactly the key `feats`. Re-run Cell 7 and verify:
```python
import scipy.io as sio
sample = sio.loadmat('/kaggle/working/Q-HEART/data/ptbxl_processed/1.mat')
print(sample.keys())       # Must contain 'feats'
print(sample['feats'].shape)  # Must be (12, 5000)
```

### Issue: `ValueError: Please provide valid path for loading checkpoint`
**Fix:** The file `ckpts/sample.bin` does not exist. Re-run the copy step in Cell 12.

### Issue: Session expires mid-training (12-hour limit reached)
**Fix:** Resume from the last saved checkpoint:
```python
!python main.py \
    --model_type meta-llama/Llama-3.2-1B-Instruct \
    --setting lora \
    --ecg_encoder_path ckpts/Add_12Enc.pt \
    --continue_training_from_checkpoint ckpts/kaggle_run/checkpoint-XXXX \
    ...
```
Replace `checkpoint-XXXX` with your last saved checkpoint folder name.

### Issue: WandB asks for login interactively and blocks the cell
**Fix:** Disable WandB entirely:
```python
import os
os.environ["WANDB_DISABLED"] = "true"
```
Run this **before** importing `train.py` or calling `main.py`.
