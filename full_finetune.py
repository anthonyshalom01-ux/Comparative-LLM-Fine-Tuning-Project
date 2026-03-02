"""
Full fine-tuning of the base causal LM for sentiment classification.
Training parameters are documented for the academic report.
"""

import argparse
import json
import os
import time
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
)
from transformers.trainer_callback import TrainerCallback
from torch.utils.data import default_collate

from . import config
from .data import get_generation_splits


def _collate_with_labels(examples):
    """Collate batch keeping precomputed labels (prompt tokens = -100)."""
    return default_collate(examples)


# ---------------------------------------------------------------------------
# Training parameters (documented for report)
# ---------------------------------------------------------------------------
FULL_FINETUNE_PARAMS = {
    "base_model": config.BASE_MODEL_ID,
    "output_dir": config.FULL_FT_MODEL_DIR,
    "max_seq_length": config.MAX_SEQ_LENGTH,
    "per_device_train_batch_size": config.PER_DEVICE_TRAIN_BATCH,
    "per_device_eval_batch_size": config.PER_DEVICE_EVAL_BATCH,
    "gradient_accumulation_steps": config.GRADIENT_ACCUMULATION_STEPS,
    "effective_batch_size": config.PER_DEVICE_TRAIN_BATCH * config.GRADIENT_ACCUMULATION_STEPS,
    "num_train_epochs": config.NUM_EPOCHS_FULL,
    "learning_rate": config.LEARNING_RATE_FULL,
    "warmup_ratio": config.WARMUP_RATIO,
    "weight_decay": config.WEIGHT_DECAY,
    "fp16": config.FP16,
    "bf16": config.BF16,
    "logging_steps": 10,
    "eval_strategy": "epoch",
    "save_strategy": "epoch",
    "save_total_limit": 2,
    "load_best_model_at_end": True,
    "metric_for_best_model": "eval_loss",
}


class TimingCallback(TrainerCallback):
    def __init__(self):
        self.start = None
        self.end = None

    def on_train_begin(self, args, state, control, **kwargs):
        self.start = time.time()

    def on_train_end(self, args, state, control, **kwargs):
        self.end = time.time()


def run_full_finetune(
    max_train_samples: int = 0,
    max_val_samples: int = 0,
    output_dir: str = None,
) -> dict:
    output_dir = output_dir or config.FULL_FT_MODEL_DIR
    os.makedirs(output_dir, exist_ok=True)

    splits, tokenizer = get_generation_splits(
        max_train=max_train_samples,
        max_val=max_val_samples,
        max_test=0,
    )
    train_ds = splits["train"]
    val_ds = splits["validation"]

    data_collator = _collate_with_labels

    model = AutoModelForCausalLM.from_pretrained(
        config.BASE_MODEL_ID,
        cache_dir=config.DATA_CACHE,
        torch_dtype=torch.float16 if config.FP16 and torch.cuda.is_available() else torch.float32,
        trust_remote_code=True,
    )

    training_args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=FULL_FINETUNE_PARAMS["per_device_train_batch_size"],
        per_device_eval_batch_size=FULL_FINETUNE_PARAMS["per_device_eval_batch_size"],
        gradient_accumulation_steps=FULL_FINETUNE_PARAMS["gradient_accumulation_steps"],
        num_train_epochs=FULL_FINETUNE_PARAMS["num_train_epochs"],
        learning_rate=FULL_FINETUNE_PARAMS["learning_rate"],
        warmup_ratio=FULL_FINETUNE_PARAMS["warmup_ratio"],
        weight_decay=FULL_FINETUNE_PARAMS["weight_decay"],
        fp16=FULL_FINETUNE_PARAMS["fp16"] and torch.cuda.is_available(),
        bf16=FULL_FINETUNE_PARAMS["bf16"] and torch.cuda.is_available(),
        logging_steps=FULL_FINETUNE_PARAMS["logging_steps"],
        eval_strategy=FULL_FINETUNE_PARAMS["eval_strategy"],
        save_strategy=FULL_FINETUNE_PARAMS["save_strategy"],
        save_total_limit=FULL_FINETUNE_PARAMS["save_total_limit"],
        load_best_model_at_end=FULL_FINETUNE_PARAMS["load_best_model_at_end"],
        metric_for_best_model=FULL_FINETUNE_PARAMS["metric_for_best_model"],
        report_to="none",
    )

    timing = TimingCallback()
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=data_collator,
        callbacks=[timing],
    )

    trainer.train()
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    wall_time = (timing.end or time.time()) - (timing.start or 0)
    train_result = {k: float(v) for k, v in trainer.state.log_history[-1].items() if isinstance(v, (int, float))}

    meta = {
        "training_params": FULL_FINETUNE_PARAMS,
        "wall_time_seconds": wall_time,
        "n_train": len(train_ds),
        "n_val": len(val_ds),
        "final_log": train_result,
    }
    with open(os.path.join(output_dir, "training_metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_train", type=int, default=0)
    parser.add_argument("--max_val", type=int, default=0)
    parser.add_argument("--output_dir", type=str, default=config.FULL_FT_MODEL_DIR)
    args = parser.parse_args()
    run_full_finetune(
        max_train_samples=args.max_train,
        max_val_samples=args.max_val,
        output_dir=args.output_dir,
    )
