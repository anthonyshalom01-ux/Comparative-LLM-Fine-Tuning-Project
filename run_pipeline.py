"""
Run the full pipeline: baseline -> full FT -> QLoRA -> comparative evaluation.
Use --quick for small data (500 train, 200 val/test) for testing on limited hardware.
Use --tiny for minimal data (80 train, 40 val/test) for CPU.
Run from project root: python run_pipeline.py [--quick|--tiny]
"""

import argparse
import os
import sys

# Unbuffered output so progress is visible when run in background
sys.stdout.reconfigure(line_buffering=True) if hasattr(sys.stdout, "reconfigure") else None
sys.stderr.reconfigure(line_buffering=True) if hasattr(sys.stderr, "reconfigure") else None

# Ensure project root is on path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Run from project root so that "python -m src.xxx" finds src
os.chdir(PROJECT_ROOT)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="Use small data (500 train, 200 val/test)")
    parser.add_argument("--tiny", action="store_true", help="Minimal data for CPU (80 train, 40 val/test)")
    parser.add_argument("--skip_full_ft", action="store_true", help="Skip full fine-tuning (e.g. not enough GPU)")
    parser.add_argument("--skip_qlora", action="store_true", help="Skip QLoRA fine-tuning")
    args = parser.parse_args()

    if args.tiny:
        max_train, max_val, max_test = 80, 40, 40
    elif args.quick:
        max_train, max_val, max_test = 500, 200, 200
    else:
        max_train = max_val = max_test = 0

    print("Step 1: Baseline evaluation...", flush=True)
    from src.baseline_eval import run_baseline_eval
    run_baseline_eval(max_samples=max_test or 0, output_path=os.path.join("outputs", "baseline_predictions.json"))
    print("Done.\n", flush=True)

    if not args.skip_full_ft:
        print("Step 2: Full fine-tuning...", flush=True)
        from src.full_finetune import run_full_finetune
        run_full_finetune(max_train_samples=max_train, max_val_samples=max_val)
        print("Done.\n", flush=True)
    else:
        print("Step 2: Skipped (--skip_full_ft).\n", flush=True)

    if not args.skip_qlora:
        print("Step 3: QLoRA fine-tuning...", flush=True)
        from src.qlora_finetune import run_qlora_finetune
        run_qlora_finetune(max_train_samples=max_train, max_val_samples=max_val)
        print("Done.\n", flush=True)
    else:
        print("Step 3: Skipped (--skip_qlora).\n", flush=True)

    print("Step 4: Comparative evaluation...", flush=True)
    from src.evaluate import run_comparative_evaluation, print_comparison
    comp = run_comparative_evaluation(
        baseline_results_path=os.path.join("outputs", "baseline_predictions.json"),
        full_ft_path=os.path.join("outputs", "full_finetuned") if not args.skip_full_ft else None,
        qlora_path=os.path.join("outputs", "qlora_finetuned") if not args.skip_qlora else None,
        test_max_samples=max_test or 0,
    )
    print_comparison(comp)
    print("\nResults saved to outputs/comparative_results.json", flush=True)


if __name__ == "__main__":
    main()
