"""Quick status check for pipeline outputs."""
import os
import json

outputs_dir = "outputs"
print(f"Checking outputs directory: {outputs_dir}\n")

if not os.path.exists(outputs_dir):
    print("[!] Outputs directory does not exist yet.")
    print("   Baseline evaluation may still be running...")
else:
    files = os.listdir(outputs_dir)
    if not files:
        print("[!] Outputs directory exists but is empty.")
        print("   Baseline evaluation may still be running...")
    else:
        print("[OK] Found files:")
        for f in files:
            path = os.path.join(outputs_dir, f)
            size = os.path.getsize(path) if os.path.isfile(path) else "dir"
            print(f"   - {f} ({size})")
        
        baseline_path = os.path.join(outputs_dir, "baseline_predictions.json")
        if os.path.exists(baseline_path):
            print("\n[RESULTS] Baseline results:")
            try:
                with open(baseline_path) as fp:
                    data = json.load(fp)
                    if "metrics" in data:
                        m = data["metrics"]
                        print(f"   Accuracy: {m.get('accuracy', 'N/A'):.4f}" if isinstance(m.get('accuracy'), (int, float)) else f"   Accuracy: {m.get('accuracy', 'N/A')}")
                        print(f"   F1 Score: {m.get('f1_binary', 'N/A'):.4f}" if isinstance(m.get('f1_binary'), (int, float)) else f"   F1 Score: {m.get('f1_binary', 'N/A')}")
                        print(f"   Samples: {m.get('n_samples', 'N/A')}")
            except Exception as e:
                print(f"   Error reading: {e}")
