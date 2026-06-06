import os
import sys
import torch

# Workaround for macOS MPS allocator bug in PyTorch:
# Disable CUDA/MPS cache freeing and hide the accelerator to force CPU-only mode for quantization.
torch.cuda.empty_cache = lambda: None
torch.backends.mps.is_available = lambda: False
torch.backends.mps.is_built = lambda: False
try:
    import torch.accelerator
    torch.accelerator.is_available = lambda: False
except (ImportError, AttributeError):
    pass

from transformers import AutoModelForCausalLM, AutoTokenizer
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier

def main():
    model_id = "Qwen/Qwen2.5-0.5B-Instruct"
    output_dir = "./qwen2.5-0.5b-fp8"
    
    print(f"--- Quantization Lab: Compressing {model_id} to FP8 ---")
    print(f"Loading base model and tokenizer from Hugging Face...")
    
    try:
        # Load to CPU first to avoid memory spikes before quantization
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype="auto", device_map="cpu")
        tokenizer = AutoTokenizer.from_pretrained(model_id)
    except Exception as e:
        print(f"Error loading model: {e}", file=sys.stderr)
        sys.exit(1)
        
    print("Defining FP8 quantization recipe (targets: Linear, scheme: FP8_DYNAMIC, ignore: lm_head)...")
    recipe = QuantizationModifier(
        targets="Linear",
        scheme="FP8_DYNAMIC",
        ignore=["lm_head"]
    )
    
    print("Applying quantization via llmcompressor oneshot (this is data-free and fast)...")
    try:
        oneshot(model=model, recipe=recipe)
    except Exception as e:
        import traceback
        print("Error applying oneshot quantization:", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        sys.exit(1)
        
    print(f"Saving quantized model and tokenizer to: {output_dir}...")
    try:
        model.save_pretrained(output_dir)
        tokenizer.save_pretrained(output_dir)
        print("--- Quantization complete successfully! ---")
        
        # Print directory size
        size_bytes = 0
        for root, dirs, files in os.walk(output_dir):
            for f in files:
                size_bytes += os.path.getsize(os.path.join(root, f))
        size_mb = size_bytes / (1024 * 1024)
        print(f"Quantized model size on disk: {size_mb:.2f} MB")
    except Exception as e:
        print(f"Error saving model: {e}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()
