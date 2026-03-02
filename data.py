"""
Data loading, train/validation/test splits, and preprocessing for sentiment analysis.
Uses GLUE SST-2 with a proper hold-out test set.
"""

import os
from typing import Dict, List, Tuple

from datasets import load_dataset
from transformers import AutoTokenizer

from . import config


def get_sst2_splits(
    train_ratio: float = config.TRAIN_RATIO,
    val_ratio: float = config.VAL_RATIO,
    test_ratio: float = config.TEST_RATIO,
    seed: int = config.RANDOM_SEED,
    max_train: int = 0,
    max_val: int = 0,
    max_test: int = 0,
) -> Dict:
    """
    Load GLUE SST-2 and create train/validation/test splits.
    GLUE provides 'train' and 'validation'; we split 'train' into train/val/test
    so we have a proper held-out test set.
    """
    raw = load_dataset(
        config.DATASET_NAME,
        config.DATASET_CONFIG,
        cache_dir=config.DATA_CACHE,
        trust_remote_code=True,
    )
    train_ds = raw["train"]
    glue_val = raw["validation"]  # GLUE's official validation

    # Split training into train / val / test by indices
    n = len(train_ds)
    n_test = max(1, int(n * test_ratio))
    n_val = max(1, int(n * val_ratio))
    n_train = n - n_test - n_val

    indices = train_ds.shuffle(seed=seed).select(range(n))
    train_indices = list(range(0, n_train))
    val_indices = list(range(n_train, n_train + n_val))
    test_indices = list(range(n_train + n_val, n))

    train_split = indices.select(train_indices)
    val_split = indices.select(val_indices)
    test_split = indices.select(test_indices)

    if max_train > 0:
        train_split = train_split.select(range(min(max_train, len(train_split))))
    if max_val > 0:
        val_split = val_split.select(range(min(max_val, len(val_split))))
    if max_test > 0:
        test_split = test_split.select(range(min(max_test, len(test_split))))

    return {
        "train": train_split,
        "validation": val_split,
        "test": test_split,
        "glue_validation": glue_val,
    }


def get_tokenizer():
    return AutoTokenizer.from_pretrained(
        config.BASE_MODEL_ID,
        cache_dir=config.DATA_CACHE,
        trust_remote_code=True,
    )


def format_sentence(sentence: str) -> str:
    """Clean sentence for model input."""
    return sentence.strip()


def tokenize_function(examples: Dict, tokenizer, max_length: int = config.MAX_SEQ_LENGTH):
    """Tokenize with truncation and padding."""
    texts = [format_sentence(s) for s in examples["sentence"]]
    out = tokenizer(
        texts,
        truncation=True,
        max_length=max_length,
        padding="max_length",
        return_tensors=None,
    )
    out["labels"] = examples["label"]
    return out


def get_processed_splits(
    max_train: int = 0,
    max_val: int = 0,
    max_test: int = 0,
) -> Tuple[Dict, object]:
    """
    Returns processed datasets (tokenized) and tokenizer.
    max_* > 0 caps dataset size for quick experiments on limited hardware.
    """
    splits = get_sst2_splits(max_train=max_train, max_val=max_val, max_test=max_test)
    tokenizer = get_tokenizer()

    def tokenize_map(examples):
        return tokenize_function(examples, tokenizer)

    train_ds = splits["train"].map(
        tokenize_map,
        batched=True,
        remove_columns=splits["train"].column_names,
        desc="Tokenize train",
    )
    val_ds = splits["validation"].map(
        tokenize_map,
        batched=True,
        remove_columns=splits["validation"].column_names,
        desc="Tokenize val",
    )
    test_ds = splits["test"].map(
        tokenize_map,
        batched=True,
        remove_columns=splits["test"].column_names,
        desc="Tokenize test",
    )

    train_ds.set_format("torch")
    val_ds.set_format("torch")
    test_ds.set_format("torch")

    return {
        "train": train_ds,
        "validation": val_ds,
        "test": test_ds,
        "tokenizer": tokenizer,
        "raw_splits": splits,
    }, tokenizer


def _prompt_and_response(sentence: str, label: int) -> Tuple[str, str]:
    """Prompt for chat model; response is single word for sentiment."""
    prompt = (
        "<|system|>\nYou are a sentiment classifier. Reply with one word: positive or negative.\n"
        "<|user|>\n{s}\n<|assistant|>\n".format(s=sentence.strip())
    )
    response = "positive" if label == 1 else "negative"
    return prompt, response


def get_generation_splits(
    max_train: int = 0,
    max_val: int = 0,
    max_test: int = 0,
):
    """
    Datasets for generation-based training: full sequence = prompt + response,
    labels = -100 for prompt tokens, token ids for response (so only response is trained).
    """
    raw_splits = get_sst2_splits(max_train=max_train, max_val=max_val, max_test=max_test)
    tokenizer = get_tokenizer()

    max_len = config.MAX_SEQ_LENGTH

    def map_fn(example_batch):
        input_ids_list = []
        attention_mask_list = []
        labels_list = []
        for s, l in zip(example_batch["sentence"], example_batch["label"]):
            p, r = _prompt_and_response(s, l)
            prompt_ids = tokenizer(p, truncation=True, max_length=max_len, add_special_tokens=True)["input_ids"]
            resp_ids = tokenizer(r, add_special_tokens=False)["input_ids"]
            full_ids = prompt_ids + resp_ids
            if len(full_ids) > max_len:
                full_ids = full_ids[-max_len:]
                resp_len = min(len(resp_ids), max_len)
                lab = [-100] * (max_len - resp_len) + resp_ids[-resp_len:] if resp_len else [-100] * max_len
            else:
                prompt_len = len(prompt_ids)
                lab = [-100] * prompt_len + resp_ids + [-100] * (max_len - len(full_ids))
            pad_len = max_len - len(full_ids)
            full_ids = full_ids + [tokenizer.pad_token_id or tokenizer.eos_token_id] * pad_len
            if len(lab) < max_len:
                lab = lab + [-100] * (max_len - len(lab))
            attn = [1] * (max_len - pad_len) + [0] * pad_len
            input_ids_list.append(full_ids)
            attention_mask_list.append(attn)
            labels_list.append(lab)
        return {
            "input_ids": input_ids_list,
            "attention_mask": attention_mask_list,
            "labels": labels_list,
        }

    splits = {}
    for split_name in ["train", "validation", "test"]:
        ds = raw_splits[split_name]
        ds = ds.map(
            map_fn,
            batched=True,
            remove_columns=ds.column_names,
            desc=f"Tokenize {split_name} (generation)",
        )
        ds.set_format("torch")
        splits[split_name] = ds
    splits["tokenizer"] = tokenizer
    splits["raw_splits"] = raw_splits
    return splits, tokenizer


if __name__ == "__main__":
    # Quick sanity check
    splits = get_sst2_splits()
    print("Train size:", len(splits["train"]))
    print("Val size:", len(splits["validation"]))
    print("Test size:", len(splits["test"]))
    proc, tok = get_processed_splits(max_train=100, max_val=50, max_test=50)
    print("Sample keys:", list(proc["train"][0].keys()))
