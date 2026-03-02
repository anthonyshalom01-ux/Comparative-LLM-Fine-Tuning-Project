"""
Configuration and constants for the comparative LLM fine-tuning project.
Assumes limited hardware (e.g., single GPU with 8–12 GB VRAM or CPU fallback).
"""
import os
from typing import Optional

# ---------------------------------------------------------------------------
# Base model (efficient, academically strong, fits limited hardware)
# Alternatives: Qwen2-0.5B, microsoft/phi-2 (larger), TinyLlama-1.1B
# ---------------------------------------------------------------------------
BASE_MODEL_ID = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

# Application domain: Sentiment Analysis
# Dataset: Stanford Sentiment Treebank v2 (SST-2) — binary, well-established
DATASET_NAME = "glue"
DATASET_CONFIG = "sst2"

# Splits: 80% train, 10% validation, 10% test (from GLUE SST-2; we hold out test)
TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
TEST_RATIO = 0.1
RANDOM_SEED = 42

# Paths
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")
DATA_CACHE = os.path.join(PROJECT_ROOT, "data_cache")
BASELINE_PREDS_PATH = os.path.join(OUTPUT_DIR, "baseline_predictions.json")
FULL_FT_MODEL_DIR = os.path.join(OUTPUT_DIR, "full_finetuned")
QLORA_MODEL_DIR = os.path.join(OUTPUT_DIR, "qlora_finetuned")

# Training (tuned for CPU: small batch, no fp16)
import torch
_ON_CPU = not torch.cuda.is_available()
MAX_SEQ_LENGTH = 128
PER_DEVICE_TRAIN_BATCH = 1 if _ON_CPU else 2
PER_DEVICE_EVAL_BATCH = 2 if _ON_CPU else 4
GRADIENT_ACCUMULATION_STEPS = 8  # effective batch = 1*8 = 8 on CPU
NUM_EPOCHS_FULL = 2
NUM_EPOCHS_QLORA = 3
LEARNING_RATE_FULL = 2e-5
LEARNING_RATE_QLORA = 2e-4
WARMUP_RATIO = 0.1
WEIGHT_DECAY = 0.01
FP16 = False if _ON_CPU else True
BF16 = False

# QLoRA (no 4-bit on CPU; bitsandbytes 4-bit is GPU-only)
QLORA_R = 16
QLORA_ALPHA = 32
QLORA_DROPOUT = 0.05
QLORA_TARGET_MODULES = ["q_proj", "v_proj", "k_proj", "o_proj"]  # TinyLlama
USE_4BIT = False if _ON_CPU else True
BNB_4BIT_COMPUTE_DTYPE = "float16"
BNB_4BIT_QUANT_TYPE = "nf4"

# Label mapping for SST-2 (0: negative, 1: positive)
LABEL_IDS = {"negative": 0, "positive": 1}
ID_TO_LABEL = {0: "negative", 1: "positive"}

for d in [OUTPUT_DIR, DATA_CACHE]:
    os.makedirs(d, exist_ok=True)
