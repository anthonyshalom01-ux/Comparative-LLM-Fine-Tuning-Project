"""
Unified evaluation and comparative analysis: Baseline, Full Fine-Tuning, QLoRA.
Produces metrics (accuracy, F1) and a comparison summary.
"""

import argparse
import json
import os
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
try:
    from transformers import BitsAndBytesConfig
except Exception:
    BitsAndBytesConfig = None
from peft import PeftModel
from sklearn.metrics import accuracy_score, f1_score, classification_report

from . import config
from .data import get_sst2_splits
from .baseline_eval import prompt_for_sentiment, predict_single


def load_model_and_tokenizer(model_path: str, is_peft: bool = False, base_model_id: str = None):
    """Load either a full model or a PEFT adapter on top of base model."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    base_id = base_model_id or config.BASE_MODEL_ID
    tokenizer = AutoTokenizer.from_pretrained(
        model_path if os.path.isdir(model_path) else base_id,
        cache_dir=config.DATA_CACHE,
        trust_remote_code=True,
    )
    if is_peft:
        bnb_config = (BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
        ) if device == "cuda" and BitsAndBytesConfig is not None else None)
        base = AutoModelForCausalLM.from_pretrained(
            base_id,
            quantization_config=bnb_config,
            device_map="auto" if device == "cuda" else None,
            cache_dir=config.DATA_CACHE,
            torch_dtype=torch.float16 if device == "cuda" else torch.float32,
            trust_remote_code=True,
        )
        model = PeftModel.from_pretrained(base, model_path)
        model = model.merge_and_unload()
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            cache_dir=config.DATA_CACHE,
            torch_dtype=torch.float16 if config.FP16 and device == "cuda" else torch.float32,
            device_map="auto" if device == "cuda" else None,
            trust_remote_code=True,
        )
    if device == "cuda" and not is_peft:
        model = model.to(device)
    model.eval()
    return model, tokenizer, device


def evaluate_model(
    model_path: str,
    test_sentences: list,
    test_labels: list,
    is_peft: bool = False,
    base_model_id: str = None,
    max_samples: int = 0,
) -> dict:
    """Run model on test set and return metrics and predictions."""
    model, tokenizer, device = load_model_and_tokenizer(model_path, is_peft=is_peft, base_model_id=base_model_id)
    if max_samples > 0:
        test_sentences = test_sentences[:max_samples]
        test_labels = test_labels[:max_samples]
    preds = []
    for sent in tqdm(test_sentences, desc=f"Eval {os.path.basename(model_path)}"):
        pred = predict_single(model, tokenizer, sent, device)
        preds.append(pred)
    labels = list(test_labels)
    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds, average="binary")
    report = classification_report(labels, preds, target_names=["negative", "positive"], output_dict=True)
    return {
        "accuracy": float(acc),
        "f1_binary": float(f1),
        "classification_report": report,
        "n_samples": len(labels),
        "predictions": preds,
        "labels": labels,
    }


def run_comparative_evaluation(
    baseline_results_path: str = None,
    full_ft_path: str = None,
    qlora_path: str = None,
    test_max_samples: int = 0,
    output_dir: str = None,
) -> dict:
    """
    Evaluate baseline (from saved JSON), full FT model, and QLoRA model on the same test set.
    If a path is None, that model is skipped.
    """
    output_dir = output_dir or config.OUTPUT_DIR
    os.makedirs(output_dir, exist_ok=True)

    splits = get_sst2_splits()
    test_sentences = splits["test"]["sentence"]
    test_labels = splits["test"]["label"]
    if test_max_samples > 0:
        test_sentences = test_sentences[:test_max_samples]
        test_labels = test_labels[:test_max_samples]

    results = {}

    if baseline_results_path and os.path.exists(baseline_results_path):
        with open(baseline_results_path) as f:
            data = json.load(f)
        results["baseline"] = {
            "accuracy": data["metrics"]["accuracy"],
            "f1_binary": data["metrics"]["f1_binary"],
            "classification_report": data["metrics"]["classification_report"],
            "n_samples": data["metrics"]["n_samples"],
        }
    else:
        from .baseline_eval import run_baseline_eval
        baseline_res = run_baseline_eval(max_samples=test_max_samples or 0, output_path=os.path.join(output_dir, "baseline_predictions.json"))
        results["baseline"] = {
            "accuracy": baseline_res["accuracy"],
            "f1_binary": baseline_res["f1_binary"],
            "classification_report": baseline_res["classification_report"],
            "n_samples": baseline_res["n_samples"],
        }

    if full_ft_path and os.path.exists(full_ft_path):
        full_res = evaluate_model(full_ft_path, test_sentences, test_labels, is_peft=False, max_samples=test_max_samples or 0)
        results["full_finetuning"] = {k: v for k, v in full_res.items() if k != "predictions" and k != "labels"}
        with open(os.path.join(output_dir, "full_ft_predictions.json"), "w") as f:
            json.dump({"predictions": full_res["predictions"], "labels": full_res["labels"]}, f)
    else:
        results["full_finetuning"] = None

    if qlora_path and os.path.exists(qlora_path):
        qlora_res = evaluate_model(qlora_path, test_sentences, test_labels, is_peft=True, max_samples=test_max_samples or 0)
        results["qlora"] = {k: v for k, v in qlora_res.items() if k != "predictions" and k != "labels"}
        with open(os.path.join(output_dir, "qlora_predictions.json"), "w") as f:
            json.dump({"predictions": qlora_res["predictions"], "labels": qlora_res["labels"]}, f)
    else:
        results["qlora"] = None

    comparison = {
        "baseline": results["baseline"],
        "full_finetuning": results["full_finetuning"],
        "qlora": results["qlora"],
        "test_n_samples": len(test_sentences),
    }
    out_path = os.path.join(output_dir, "comparative_results.json")
    with open(out_path, "w") as f:
        json.dump(comparison, f, indent=2)
    return comparison


def print_comparison(comparison: dict):
    """Print a formatted comparison table."""
    print("\n" + "=" * 60)
    print("COMPARATIVE EVALUATION (Sentiment Classification)")
    print("=" * 60)
    print(f"Test samples: {comparison.get('test_n_samples', 'N/A')}\n")
    for name, key in [("Baseline (no FT)", "baseline"), ("Full Fine-Tuning", "full_finetuning"), ("QLoRA", "qlora")]:
        r = comparison.get(key)
        if r is None:
            print(f"{name}: not run")
            continue
        print(f"{name}:")
        print(f"  Accuracy: {r['accuracy']:.4f}")
        print(f"  F1 (binary): {r['f1_binary']:.4f}")
        print()
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline_results", type=str, default=config.BASELINE_PREDS_PATH)
    parser.add_argument("--full_ft", type=str, default=config.FULL_FT_MODEL_DIR)
    parser.add_argument("--qlora", type=str, default=config.QLORA_MODEL_DIR)
    parser.add_argument("--test_max_samples", type=int, default=0)
    parser.add_argument("--output_dir", type=str, default=config.OUTPUT_DIR)
    args = parser.parse_args()
    comp = run_comparative_evaluation(
        baseline_results_path=args.baseline_results,
        full_ft_path=args.full_ft,
        qlora_path=args.qlora,
        test_max_samples=args.test_max_samples,
        output_dir=args.output_dir,
    )
    print_comparison(comp)
