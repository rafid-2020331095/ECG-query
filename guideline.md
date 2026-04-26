# Q-HEART: Full Setup & Run Guideline

## Table of Contents
1. [System Requirements](#1-system-requirements)
2. [Environment Setup](#2-environment-setup)
3. [Project Directory Structure](#3-project-directory-structure)
4. [Dataset Preparation](#4-dataset-preparation)
5. [ECG Encoder Checkpoint](#5-ecg-encoder-checkpoint)
6. [Build the FAISS Retrieval Index](#6-build-the-faiss-retrieval-index)
7. [Fix Hardcoded Paths](#7-fix-hardcoded-paths)
8. [Training](#8-training)
9. [Evaluation](#9-evaluation)
10. [Key Arguments Reference](#10-key-arguments-reference)
11. [Common Issues & Tips](#11-common-issues--tips)

---

## 1. System Requirements

| Item | Requirement |
|---|---|
| OS | Linux (recommended) or Windows |
| Python | 3.9 |
| CUDA | 11.8 (for GPU training) |
| GPU VRAM | ≥ 16 GB (24 GB+ recommended for full batch) |
| RAM | ≥ 32 GB |
| Disk | ≥ 100 GB (datasets are large) |

> **CPU-only mode is possible but extremely slow. GPU is strongly recommended.**

---

## 2. Environment Setup

### Step 1 — Clone the repository
```bash
git clone https://github.com/manhph2211/Q-HEART.git
cd Q-HEART
```

### Step 2 — Create and activate a Conda environment
```bash
conda create -n qheart python=3.9
conda activate qheart
```

### Step 3 — Install PyTorch with CUDA support
```bash
# For CUDA 11.8 (recommended):
pip install torch --index-url https://download.pytorch.org/whl/cu118

# For CPU only (not recommended for training):
pip install torch
```

### Step 4 — Install all other dependencies
```bash
pip install -r requirements.txt
```

### Step 5 — Install FAISS (required for retrieval)
```bash
# GPU version (recommended):
conda install -c pytorch faiss-gpu

# CPU version (if no GPU available):
conda install -c pytorch faiss-cpu
```

> `faiss` is NOT in `requirements.txt` — you must install it separately via conda.

### Step 6 — (Optional) Login to Weights & Biases for training logs
```bash
wandb login
```
> Training uses WandB by default (`report_to="wandb"` in `train.py`). If you want to skip it, set environment variable `WANDB_DISABLED=true`.

---

## 3. Project Directory Structure

After setup, your project root should look like this:

```
Q-HEART/
├── configs/
│   ├── ECGEncoder.json        # ECG encoder architecture config
│   ├── LLM.json               # LLM config (currently empty)
│   └── SCPMapper.json         # Prefix mapper config
├── data/
│   ├── manifest/              # TSV files with QA splits
│   │   ├── ptbxl_ecg_qa/
│   │   │   ├── train_qa_with_new_context.tsv
│   │   │   ├── valid_qa_with_new_context.tsv
│   │   │   └── test_qa_with_context.tsv
│   │   └── mimic_ecg_qa/
│   │       ├── train_qa_with_new_context.tsv
│   │       ├── valid_qa_with_new_context.tsv
│   │       └── test_qa_with_context.tsv
│   └── raw/
│       ├── ecg_index.faiss    # Built by retrieve.py
│       └── ecg_index.json     # Built by retrieve.py
├── ckpts/
│   └── Add_12Enc.pt           # Pre-trained ECG encoder checkpoint
├── models/
├── main.py
├── train.py
├── dataloader.py
├── retrieve.py
├── utils.py
└── requirements.txt
```

Create required directories manually if they don't exist:
```bash
mkdir -p data/manifest/ptbxl_ecg_qa
mkdir -p data/manifest/mimic_ecg_qa
mkdir -p data/raw
mkdir -p ckpts
```

---

## 4. Dataset Preparation

Q-HEART uses four datasets. Download and pre-process each one:

### Dataset 1 — ECG-QA (Primary fine-tuning dataset)
- Source: https://github.com/Jwoo5/ecg-qa
- Contains QA pairs linked to **PTB-XL** ECG records.
- Download the data splits (TSV files) and place them in `data/manifest/ptbxl_ecg_qa/`.
- The TSV files must have the columns: `ecg_id`, `question`, `answer`, `question_type`, `attribute`.

### Dataset 2 — PTB-XL (ECG signal source for QA)
- Source: https://physionet.org/content/ptb-xl/1.0.3/
- Access request may be required on PhysioNet.
- After downloading, pre-process the raw `.dat` / `.hea` files into `.mat` files where each file contains:
  - `feats`: numpy array of shape `(12, 5000)` — 12-lead ECG at 500 Hz
- Place all `.mat` files in a single flat directory, e.g.:  
  `/path/to/ptbxl/processed_qa_data/00001.mat`, `00002.mat`, ...

### Dataset 3 — MIMIC-IV-ECG (for FAISS retrieval index)
- Source: https://physionet.org/content/mimic-iv-ecg/1.0/
- Requires PhysioNet credentialed access.
- Pre-process into `.mat` files with **two keys**:
  - `feats`: shape `(12, 5000)` — ECG signal
  - `text`: string — associated clinical report
- Place all `.mat` files in a directory, e.g.: `/path/to/mimic/processed_data/`

### Dataset 4 — MIMIC-ECG-QA (Optional MIMIC fine-tuning)
- Source: https://github.com/Jwoo5/ecg-qa (MIMIC variant)
- Place TSV splits in `data/manifest/mimic_ecg_qa/`.

> **Data split TSV files must already include a `context` column** (retrieved reports).  
> If they don't, run the retrieval step in Section 6 first.

---

## 5. ECG Encoder Checkpoint

The ECG encoder must be **pre-trained** before training the full Q-HEART model.

### Option A — Download the pre-trained checkpoint from HuggingFace (Recommended)
```python
from huggingface_hub import hf_hub_download

hf_hub_download(
    repo_id="Manhph2211/Q-HEART",
    filename="Add_12Enc.pt",
    local_dir="ckpts/"
)
```
Or visit: https://huggingface.co/Manhph2211/Q-HEART

The file should be saved as `ckpts/Add_12Enc.pt`.

### Option B — Use the Fast Load (inference only)
```python
from transformers import AutoModel
model = AutoModel.from_pretrained("Manhph2211/Q-HEART", trust_remote_code=True, dtype="auto")
```

### Verify the checkpoint loads correctly
```bash
python models/ecg_encoder/ecg_encoder.py
```
Expected output:
```
Loaded ECG encoder ...
torch.Size([4, 1, 768])
```

---

## 6. Build the FAISS Retrieval Index

This step encodes all MIMIC-IV-ECG clinical reports and indexes them so each ECG in the QA dataset can retrieve similar historical reports as context.

### Step 1 — Edit `retrieve.py` to point to your MIMIC data path

Open `retrieve.py` and update `data_root` at the bottom:
```python
# Line 149 — change this path to your actual MIMIC processed data directory:
data_root = "/your/actual/path/to/mimic/processed_data"
```

Also update the manifest CSV paths (lines 145–147) to match your split files:
```python
train_data_csv_path = f"data/manifest/mimic_ecg_qa/train_qa.tsv"
val_data_csv_path   = f"data/manifest/mimic_ecg_qa/valid_qa.tsv"
test_data_csv_path  = f"data/manifest/mimic_ecg_qa/test_qa.tsv"
```

### Step 2 — Build the FAISS index from MIMIC data
```bash
# Comment out the retrieval loop at the bottom of retrieve.py first,
# then uncomment the faiss_write line:
#   faiss_write(ecg_encoder, "/your/path/to/mimic/processed_data")

python retrieve.py
```
This creates:
- `data/raw/ecg_index.faiss`
- `data/raw/ecg_index.json`

### Step 3 — Run retrieval to enrich TSV files with context
After building the index, run retrieval over your QA manifest TSV files to add the `context` column:
```bash
python retrieve.py
```
This generates new TSV files like:
- `data/manifest/ptbxl_ecg_qa/train_qa_with_new_context.tsv`
- `data/manifest/ptbxl_ecg_qa/valid_qa_with_new_context.tsv`
- `data/manifest/ptbxl_ecg_qa/test_qa_with_context.tsv`

> These are the exact files `main.py` expects to load.

---

## 7. Fix Hardcoded Paths

`main.py` has hardcoded Linux server paths that **must be updated** before running locally.

Open `main.py` and change lines 72–87:

```python
# BEFORE (hardcoded server paths):
finetune_dataset_path = "/workspace/ecg_foundation_model/data/downstream/ptbxl/processed_qa_data"
evaluate_dataset_path = "/workspace/ecg_foundation_model/data/downstream/ptbxl/processed_qa_data"

# AFTER (your actual local paths):
finetune_dataset_path = "/your/actual/path/to/ptbxl/processed_qa_data"
evaluate_dataset_path = "/your/actual/path/to/ptbxl/processed_qa_data"
```

Same for MIMIC paths if you use `--finetune_dataset_path mimic`:
```python
finetune_dataset_path = "/your/actual/path/to/mimic/processed_data"
```

---

## 8. Training

### Basic training command (PTB-XL, LoRA, Llama-3.2-1B)
```bash
python main.py \
  --model_type meta-llama/Llama-3.2-1B-Instruct \
  --setting lora \
  --mapping_type Transformer \
  --ecg_encoder_path ckpts/Add_12Enc.pt \
  --finetune_dataset_path ptbxl \
  --batch_size 16 \
  --epochs 5 \
  --lr 5e-5 \
  --add_context True \
  --add_options True
```

### Resume training from a checkpoint
```bash
python main.py \
  --model_type meta-llama/Llama-3.2-1B-Instruct \
  --setting lora \
  --ecg_encoder_path ckpts/Add_12Enc.pt \
  --continue_training_from_checkpoint ckpts/PTBXL/v3/<checkpoint_folder>
```

### Training output
Checkpoints are saved under:
```
ckpts/PTBXL/v3/<model>-mapping_type-<type>-setting-<setting>-.../
```
The best checkpoint is automatically selected at the end (based on validation loss).

---

## 9. Evaluation

Evaluation runs all three question types (`single-query`, `single-verify`, `single-choose`) sequentially.

### Run evaluation
```bash
python main.py \
  --eval \
  --model_type meta-llama/Llama-3.2-1B-Instruct \
  --setting lora \
  --ecg_encoder_path ckpts/Add_12Enc.pt \
  --evaluate_dataset_path ptbxl \
  --verbose
```

> The evaluation script expects a checkpoint at `ckpts/sample.bin`.  
> Copy your best trained checkpoint there:
> ```bash
> cp ckpts/PTBXL/v3/<best_checkpoint>/pytorch_model.bin ckpts/sample.bin
> ```

### Decoding parameters you can tune
```bash
--max_new_tokens 50     # Max tokens the LLM generates per answer
```

---

## 10. Key Arguments Reference

| Argument | Default | Description |
|---|---|---|
| `--model_type` | `meta-llama/Llama-3.2-1B-Instruct` | LLM backbone to use |
| `--setting` | `lora` | Fine-tuning strategy: `lora`, `frozen`, `unfrozen`, `prefixtuning`, etc. |
| `--mapping_type` | `Transformer` | ECG-to-LLM projection: `MLP`, `Transformer`, `Attention`, `MOE`, `MLPMixer` |
| `--ecg_encoder_path` | `ckpts/Add_12Enc.pt` | Path to pre-trained ECG encoder `.pt` file |
| `--finetune_dataset_path` | `ptbxl` | Dataset for training: `ptbxl` or `mimic` |
| `--evaluate_dataset_path` | `ptbxl` | Dataset for evaluation: `ptbxl` or `mimic` |
| `--batch_size` | `32` | Training batch size per device |
| `--epochs` | `5` | Number of training epochs |
| `--lr` | `5e-5` | Learning rate |
| `--prefix_length` | `12` | Number of ECG prefix tokens prepended to LLM input |
| `--freeze_ecg_encoder` | `False` | Freeze ECG encoder weights during LLM fine-tuning |
| `--add_context` | `True` | Prepend retrieved clinical reports to the prompt |
| `--add_options` | `True` | Include answer options in the prompt |
| `--question_type` | `all` | Filter by question type: `all`, `single-query`, `single-verify`, `single-choose` |
| `--eval` | flag | Run evaluation instead of training |
| `--verbose` | flag | Print extra debug output |

---

## 11. Common Issues & Tips

### Issue: `ModuleNotFoundError: No module named 'faiss'`
**Fix:** Install faiss via conda, NOT pip:
```bash
conda install -c pytorch faiss-gpu   # or faiss-cpu
```

### Issue: `FileNotFoundError: ckpts/Add_12Enc.pt`
**Fix:** Download the checkpoint from HuggingFace (see Section 5).

### Issue: `KeyError: 'feats'` when loading `.mat` files
**Fix:** Your `.mat` files must store the ECG array under the key `feats` with shape `(12, 5000)`. Re-run your pre-processing script accordingly.

### Issue: CUDA out of memory during training
**Fix options:**
- Reduce `--batch_size` (e.g., `--batch_size 8`)
- Enable 4-bit quantization by uncommenting the `BitsAndBytesConfig` block in `models/models.py` (lines 30–38) and commenting out line 40
- Use `--freeze_ecg_encoder True` to reduce the trainable parameter count

### Issue: WandB login error blocks training
**Fix:** Disable WandB:
```bash
export WANDB_DISABLED=true   # Linux/Mac
set WANDB_DISABLED=true      # Windows CMD
```

### Issue: `ValueError: Please provide valid path for loading checkpoint` during eval
**Fix:** Ensure `ckpts/sample.bin` exists and points to your trained model's state dict.

### Issue: Hardcoded `/workspace/...` paths cause `FileNotFoundError`
**Fix:** Edit `main.py` lines 72–87 to your local dataset paths (see Section 7).

### Tip: Verify everything works with a small smoke test
Before full training, verify the data pipeline loads correctly:
```python
from dataloader import CustomECGQADataset
import argparse

args = argparse.Namespace(add_context=True)
ds = CustomECGQADataset(
    data_dir="/your/ptbxl/processed_qa_data",
    csv_data_path="data/manifest/ptbxl_ecg_qa/train_qa_with_new_context.tsv",
    args=args
)
print(len(ds), ds[0])
```
