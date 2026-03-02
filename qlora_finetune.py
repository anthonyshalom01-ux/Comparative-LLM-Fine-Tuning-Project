"""
QLoRA fine-tuning: 4-bit quantized base model + LoRA adapters.
Suitable for limited hardware (e.g., 8–12 GB VRAM).
"""

import argparse
import json
import os
import time
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
)
from transformers.trainer_callback import TrainerCallback
from torch.utils.data import default_collate
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

from . import config
from .data import get_generation_splits


def _collate_with_labels(examples):
    """Collate batch keeping precomputed labels (prompt tokens = -100)."""
    return default_collate(examples)


# ---------------------------------------------------------------------------
# QLoRA parameters (documented for report)
# ---------------------------------------------------------------------------
QLORA_PARAMS = {
    "base_model": config.BASE_MODEL_ID,
    "output_dir": config.QLORA_MODEL_DIR,
    "use_4bit": config.USE_4BIT,
    "bnb_4bit_compute_dtype": config.BNB_4BIT_COMPUTE_DTYPE,
    "bnb_4bit_quant_type": config.BNB_4BIT_QUANT_TYPE,
    "lora_r": config.QLORA_R,
    "lora_alpha": config.QLORA_ALPHA,
    "lora_dropout": config.QLORA_DROPOUT,
    "lora_target_modules": config.QLORA_TARGET_MODULES,
    "max_seq_length": config.MAX_SEQ_LENGTH,
    "per_device_train_batch_size": config.PER_DEVICE_TRAIN_BATCH,
    "per_device_eval_batch_size": config.PER_DEVICE_EVAL_BATCH,
    "gradient_accumulation_steps": config.GRADIENT_ACCUMULATION_STEPS,
    "num_train_epochs": config.NUM_EPOCHS_QLORA,
    "learning_rate": config.LEARNING_RATE_QLORA,
    "warmup_ratio": config.WARMUP_RATIO,
    "weight_decay": config.WEIGHT_DECAY,
    "fp16": config.FP16,
    "bf16": config.BF16,
}


class TimingCallback(TrainerCallback):
    def __init__(self):
        self.start = None
        self.end = None

    def on_train_begin(self, args, state, control, **kwargs):
        self.start = time.time()

    def on_train_end(self, args, state, control, **kwargs):
        self.end = time.time()


def run_qlora_finetune(
    max_train_samples: int = 0,
    max_val_samples: int = 0,
    output_dir: str = None,
) -> dict:
    output_dir = output_dir or config.QLORA_MODEL_DIR
    os.makedirs(output_dir, exist_ok=True)

    splits, tokenizer = get_generation_splits(
        max_train=max_train_samples,
        max_val=max_val_samples,
        max_test=0,
    )
    train_ds = splits["train"]
    val_ds = splits["validation"]

    if QLORA_PARAMS["use_4bit"] and torch.cuda.is_available():
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=QLORA_PARAMS["bnb_4bit_quant_type"],
            bnb_4bit_compute_dtype=torch.float16 if QLORA_PARAMS["bnb_4bit_compute_dtype"] == "float16" else torch.float32,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            config.BASE_MODEL_ID,
            quantization_config=bnb_config,
            device_map="auto",
            cache_dir=config.DATA_CACHE,
            trust_remote_code=True,
        )
        model = prepare_model_for_kbit_training(model)
    else:
        # CPU or no 4-bit: load full model in float32, then apply LoRA
        model = AutoModelForCausalLM.from_pretrained(
            config.BASE_MODEL_ID,
            cache_dir=config.DATA_CACHE,
            torch_dtype=torch.float32,
            trust_remote_code=True,
        )

    lora_config = LoraConfig(
        r=QLORA_PARAMS["lora_r"],
        lora_alpha=QLORA_PARAMS["lora_alpha"],
        lora_dropout=QLORA_PARAMS["lora_dropout"],
        target_modules=QLORA_PARAMS["lora_target_modules"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)

    data_collator = _collate_with_labels

    training_args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=QLORA_PARAMS["per_device_train_batch_size"],
        per_device_eval_batch_size=QLORA_PARAMS["per_device_eval_batch_size"],
        gradient_accumulation_steps=QLORA_PARAMS["gradient_accumulation_steps"],
        num_train_epochs=QLORA_PARAMS["num_train_epochs"],
        learning_rate=QLORA_PARAMS["learning_rate"],
        warmup_ratio=QLORA_PARAMS["warmup_ratio"],
        weight_decay=QLORA_PARAMS["weight_decay"],
        fp16=QLORA_PARAMS["fp16"] and torch.cuda.is_available(),
        bf16=QLORA_PARAMS["bf16"] and torch.cuda.is_available(),
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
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
    train_result = {}
    if trainer.state.log_history:
        train_result = {k: float(v) for k, v in trainer.state.log_history[-1].items() if isinstance(v, (int, float))}

    meta = {
        "training_params": QLORA_PARAMS,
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
    parser.add_argument("--output_dir", type=str, default=config.QLORA_MODEL_DIR)
    args = parser.parse_args()
    run_qlora_finetune(
        max_train_samples=args.max_train,
        max_val_samples=args.max_val,
        output_dir=args.output_dir,
    )
