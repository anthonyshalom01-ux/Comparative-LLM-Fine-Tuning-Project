"""
Baseline evaluation of the base model (no fine-tuning) on the test set.
Uses next-token prediction at the last position to infer sentiment (binary).
"""

import json
import os
import argparse
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from sklearn.metrics import accuracy_score, f1_score, classification_report
from . import config


def get_model_and_tokenizer(device: str = None):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Loading tokenizer from {config.BASE_MODEL_ID}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(
        config.BASE_MODEL_ID,
        cache_dir=config.DATA_CACHE,
        trust_remote_code=True,
    )
    print(f"[INFO] Loading model from {config.BASE_MODEL_ID} (device: {device})...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        config.BASE_MODEL_ID,
        cache_dir=config.DATA_CACHE,
        torch_dtype=torch.float16 if config.FP16 and device == "cuda" else torch.float32,
        trust_remote_code=True,
    )
    print(f"[INFO] Moving model to {device}...", flush=True)
    model.to(device)
    model.eval()
    print("[INFO] Model loaded successfully!", flush=True)
    return model, tokenizer, device


def prompt_for_sentiment(sentence: str, tokenizer) -> str:
    """Format as a chat-style prompt; model will complete with positive/negative."""
    return f"<|system|>\nYou are a sentiment classifier. Reply with one word: positive or negative.\n<|user|>\n{sentence}\n<|assistant|>\n"


def predict_single(model, tokenizer, sentence: str, device: str) -> int:
    """Predict label 0 (negative) or 1 (positive) using model generation."""
    prompt = prompt_for_sentiment(sentence, tokenizer)
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=config.MAX_SEQ_LENGTH,
    ).to(device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=8,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    decoded = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    decoded = decoded.strip().lower()
    if "positive" in decoded or decoded.startswith("pos"):
        return 1
    if "negative" in decoded or decoded.startswith("neg"):
        return 0
    # Fallback: use logits at last token for "positive" vs "negative" token ids if available
    pos_tok = tokenizer.encode("positive", add_special_tokens=False)
    neg_tok = tokenizer.encode("negative", add_special_tokens=False)
    if not pos_tok or not neg_tok:
        return 0  # default
    with torch.no_grad():
        logits = model(**inputs).logits
    last_logits = logits[0, -1]
    pos_score = last_logits[pos_tok[0]].item() if pos_tok else -1e9
    neg_score = last_logits[neg_tok[0]].item() if neg_tok else -1e9
    return 1 if pos_score > neg_score else 0


def run_baseline_eval(
    test_data_path: str = None,
    max_samples: int = 0,
    output_path: str = config.BASELINE_PREDS_PATH,
) -> dict:
    """
    Run baseline model on test set. test_data_path can be a path to a saved
    Dataset with 'sentence' and 'label', or None to use in-memory splits.
    """
    from .data import get_sst2_splits

    model, tokenizer, device = get_model_and_tokenizer()
    print("[INFO] Loading test dataset...", flush=True)
    if test_data_path and os.path.exists(test_data_path):
        from datasets import load_from_disk
        test_ds = load_from_disk(test_data_path)
        sentences = test_ds["sentence"]
        labels = test_ds["label"]
    else:
        splits = get_sst2_splits()
        test_ds = splits["test"]
        sentences = test_ds["sentence"]
        labels = test_ds["label"]

    if max_samples > 0:
        sentences = sentences[:max_samples]
        labels = labels[:max_samples]

    print(f"[INFO] Evaluating on {len(sentences)} samples...", flush=True)
    preds = []
    for i, sent in enumerate(tqdm(sentences, desc="Baseline eval"), 1):
        pred = predict_single(model, tokenizer, sent, device)
        preds.append(pred)
        if i % 5 == 0:
            print(f"[INFO] Completed {i}/{len(sentences)} samples", flush=True)

    labels = list(labels)
    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds, average="binary")
    report = classification_report(labels, preds, target_names=["negative", "positive"], output_dict=True)

    results = {
        "accuracy": float(acc),
        "f1_binary": float(f1),
        "classification_report": report,
        "n_samples": len(labels),
    }
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w") as f:
        json.dump({"metrics": results, "predictions": preds, "labels": labels}, f, indent=2)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test_data_path", type=str, default=None)
    parser.add_argument("--max_samples", type=int, default=0, help="Cap test set size (0 = full)")
    parser.add_argument("--output", type=str, default=config.BASELINE_PREDS_PATH)
    args = parser.parse_args()
    res = run_baseline_eval(
        test_data_path=args.test_data_path,
        max_samples=args.max_samples,
        output_path=args.output,
    )
    print("Baseline metrics:", res)
