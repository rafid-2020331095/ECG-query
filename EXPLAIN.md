# Q-HEART: Project Documentation & Architecture

## 🚀 Project Overview
**Q-HEART** (ECG Question Answering via Knowledge-Informed Multimodal LLMs) is a state-of-the-art framework designed for **ECG-QA**. It allows clinicians or automated systems to ask natural language questions about Electrocardiogram (ECG) data and receive accurate, medically-grounded answers.

### Key Innovations:
1.  **Multimodal Integration**: Bridges the gap between 1D physiological signals (ECG) and textual reasoning (LLMs).
2.  **ET-Mapper**: A specialized Transformer-based mapping layer that aligns ECG features with the LLM's embedding space.
3.  **Knowledge-Informed Reasoning**: Enhances LLM performance by retrieving relevant historical clinical reports to provide context.

---

## 📁 Directory & File Structure

### 1. Root Directory
- **`main.py`**: The primary entry point. It orchestrates the training and evaluation phases, handling argument parsing, model initialization, and dataset setup.
- **`train.py`**: Contains the training logic. It implements a `CustomTrainer` (extending Hugging Face's Trainer) to handle the specific requirements of multimodal inputs (ECG + Text).
- **`dataloader.py`**: Defines `CustomECGQADataset` and `CustomDataCollatorQA`. These are responsible for loading ECG `.mat` files, processing QA pairs, and batching them for the GPU.
- **`retrieve.py`**: Implements the retrieval system. It likely uses FAISS to find similar historical clinical reports from the MIMIC-IV-ECG dataset to augment the model's prompt with "knowledge context."
- **`utils.py`**: General-purpose helper functions for logging, random seed setting, and hardware management.
- **`requirements.txt`**: List of Python dependencies (PyTorch, Transformers, Accelerate, etc.).

### 2. `/models`
- **`models.py`**: Defines the `CustomECGQAModel` class. This class acts as the "glue" that connects the ECG Encoder, the Prefix Mapper (ET-Mapper), and the LLM (e.g., Llama-3, Gemma).
- **`prefix_mappers.py`**: Implements various mapping architectures (MLP, Transformer, MOE) that transform encoded ECG features into "prefix tokens" that the LLM can understand.
- **`ecg_encoder/`**:
    - **`ecg_encoder.py`**: The high-level interface to get the ECG encoder model.
    - **`transformer.py` / `cross_layer.py`**: Core architectural components of the ECG signal processor, likely using attention mechanisms to capture temporal dependencies in ECG leads.

### 3. `/configs`
- **`ECGEncoder.json`**: Configuration for the ECG signal encoder (layers, heads, dimensions).
- **`LLM.json`**: Configuration for the Language Model.
- **`SCPMapper.json`**: Configuration for the mapping layer.

### 4. `/data`
- **`manifest/`**: Contains TSV files (e.g., `train_qa_with_new_context.tsv`) which store the questions, answers, and the paths to the corresponding ECG files and retrieved contexts.

---

## 🔄 Project Flow (Step-by-Step)

### Phase 1: Data Preparation
1.  **ECG Processing**: Raw ECG signals (from PTB-XL or MIMIC-IV) are converted into a standardized format (usually `.mat` files).
2.  **Retrieval Indexing**: Historical clinical reports are indexed (likely via FAISS) to allow real-time retrieval of "similar" cases.

### Phase 2: ECG Encoder Pre-training
*   The ECG encoder is trained to extract high-quality features from the raw 1D signals. This ensures the model "understands" the physiological patterns (like P-waves, QRS complexes).

### Phase 3: Multimodal Alignment (The Core of Q-HEART)
1.  **Mapping**: The **ET-Mapper** is trained to take the ECG features and project them into the same mathematical space as words in the LLM.
2.  **Prompt Construction**: For every question, a prompt is built:
    `[ECG Prefix Tokens] + [Retrieved Clinical Context] + [User Question]`
3.  **Fine-tuning**: The LLM (often using **LoRA** to save memory) is trained to generate the correct answer based on this combined input.

### Phase 4: Inference & Evaluation
1.  A user provides an **ECG signal** and a **Question**.
2.  The system **retrieves** relevant reports and **encodes** the ECG.
3.  The **LLM** processes the multimodal prompt and generates a clinical diagnosis or answer.
4.  **`main.py --eval`** checks the accuracy against ground-truth answers in the test set.

---

## 🛠 How to Run
- **Train**: `python main.py --model_type <model_name> --setting lora`
- **Evaluate**: `python main.py --eval --ecg_encoder_path <ckpt_path>`
