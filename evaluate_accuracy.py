import os
import sys
import torch

# Workaround for macOS PyTorch allocator bug on MPS:
# Prevent torch.cuda.empty_cache() from calling torch._C._cuda_emptyCache(), which crashes.
# This keeps the GPU (MPS) enabled for high-speed evaluation while bypassing the assert.
torch.cuda.empty_cache = lambda: None

# Enable fallback to CPU for unimplemented MPS operators
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import lm_eval

def run_evaluation(model_path, limit=20, device="mps"):
    print(f"\n--- Evaluating model: {model_path} on {device} ---")
    try:
        results = lm_eval.simple_evaluate(
            model="hf",
            model_args=f"pretrained={model_path},dtype=auto",
            tasks=["gsm8k"],
            limit=limit,
            device=device,
            batch_size=8
        )
        # Extract the main accuracy metric for GSM8K
        # GSM8K uses exact_match or acc. Let's inspect the results dictionary
        metrics = results.get("results", {}).get("gsm8k", {})
        print("Evaluation results:")
        for metric, val in metrics.items():
            if "stderr" not in metric:
                print(f"  {metric}: {val}")
        return metrics
    except Exception as e:
        print(f"Error during evaluation of {model_path}: {e}")
        import traceback
        traceback.print_exc()
        return None

def main():
    print("=== Lab 1: Accuracy Evaluation using lm-eval ===")
    print("This script will run evaluation on GSM8K (limited to 20 samples)")
    print("to compare the original model against our quantized FP8 model.")
    print("Using Apple Silicon GPU (MPS) for base, and CPU for FP8 model...")
    
    base_model = "Qwen/Qwen2.5-0.5B-Instruct"
    quant_model = "./qwen2.5-0.5b-fp8"
    
    # 1. Evaluate Base Model on GPU (MPS)
    base_results = run_evaluation(base_model, limit=1, device="mps")
    
    # 2. Evaluate Quantized Model on CPU (since MPS doesn't support Float8)
    if os.path.exists(quant_model):
        quant_results = run_evaluation(quant_model, limit=1, device="cpu")
    else:
        print(f"\nWarning: Quantized model at {quant_model} not found.")
        print("Please run prepare_model.py first.")
        quant_results = None
        
    print("\n==========================================")
    print("Summary of GSM8K Accuracy (1 Sample):")
    if base_results:
        base_acc = base_results.get("exact_match,flexible-extract", base_results.get("exact_match,strict-match", base_results.get("acc,none", "N/A")))
        print(f"  Base Model ({base_model}): {base_acc}")
    if quant_results:
        quant_acc = quant_results.get("exact_match,flexible-extract", quant_results.get("exact_match,strict-match", quant_results.get("acc,none", "N/A")))
        print(f"  Quantized Model (FP8): {quant_acc}")
    print("==========================================")

if __name__ == "__main__":
    main()
