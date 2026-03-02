# Comparative LLM Fine-Tuning Project

University-style assignment: compare **baseline** (no fine-tuning), **full fine-tuning**, and **QLoRA** on a small open-source LLM for **sentiment classification** (SST-2).

## Setup

```bash
cd "c:\Users\Minister John\Desktop\Task1"
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## Quick Run (limited hardware)

From the project root (`Task1`). For **CPU**, use `--tiny` (80 train, 40 val/test) so runs finish in a few hours:

```bash
# CPU: use --tiny (80 train, 40 val/test); run with unbuffered output to see progress
$env:PYTHONUNBUFFERED=1; python run_pipeline.py --tiny

# GPU / more data:
python run_pipeline.py --quick
```

Or run steps manually (from project root):

```bash
# 1) Baseline evaluation (no training)
python -m src.baseline_eval --max_samples 200 --output outputs/baseline_predictions.json

# 2) Full fine-tuning (needs ~8–12 GB GPU)
python -m src.full_finetune --max_train 500 --max_val 200

# 3) QLoRA fine-tuning (fits ~6–8 GB GPU)
python -m src.qlora_finetune --max_train 500 --max_val 200

# 4) Comparative evaluation
python -m src.evaluate --baseline_results outputs/baseline_predictions.json --full_ft outputs/full_finetuned --qlora outputs/qlora_finetuned --test_max_samples 200
```

Results are written to `outputs/comparative_results.json`. Use `python run_pipeline.py --quick --skip_full_ft` if you only have a small GPU and want to run baseline + QLoRA only.

## Full run (no caps)

Omit `--max_train`, `--max_val`, and `--max_samples` / `--test_max_samples` to use the full SST-2 train/val/test splits. Full fine-tuning will take longer and requires sufficient GPU memory.

## Project layout

| Path | Purpose |
|------|--------|
| `REPORT.md` | Academic implementation report (design, splits, metrics, hardware, trade-offs) |
| `src/config.py` | Model, dataset, paths, hyperparameters |
| `src/data.py` | SST-2 load, train/val/test splits, tokenization, generation-format data |
| `src/baseline_eval.py` | Baseline model evaluation |
| `src/full_finetune.py` | Full fine-tuning (Trainer + causal LM) |
| `src/qlora_finetune.py` | QLoRA fine-tuning (PEFT + 4-bit) |
| `src/evaluate.py` | Comparative evaluation and metrics |

## Requirements

- Python 3.8+
- See `requirements.txt` (PyTorch, transformers, datasets, peft, bitsandbytes, accelerate, scikit-learn).
- GPU recommended for training; 8 GB+ VRAM for full fine-tuning, 6 GB+ for QLoRA.
# Comparative-LLM-Fine-Tuning-Project
