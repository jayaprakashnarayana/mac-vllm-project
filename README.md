# macOS LLM Optimization, Evaluation, and Serving Lab

Welcome to the **macOS LLM Optimization Lab**! This project is designed specifically to run on Apple Silicon Macs (like your M4 Max) using unified memory. It showcases how to optimize, evaluate, serve, and benchmark Large Language Models locally.

## Lab Architecture

This lab is split into two modules:
1. **Lab 1: Compression & Evaluation (Enterprise Workflow)**: Apply FP8 quantization to a base Hugging Face model using `llmcompressor` (by Neural Magic), then evaluate accuracy loss on the GSM8K dataset using `lm-eval`.
2. **Lab 2: Native GPU Serving & Benchmarking (Local Workflow)**: Quantize the model to 4-bit MLX format, serve it using `mlx-lm.server` (Apple Silicon's native GPU framework), and stress-test it under load using `guidellm` to measure throughput, TTFT, and latency.

```mermaid
graph TD
    A[Qwen/Qwen2.5-0.5B-Instruct] -->|llmcompressor| B[Quantized Model FP8]
    B -->|lm-eval MPS GPU| C[Accuracy Evaluation GSM8K]
    A -->|mlx_lm.convert| D[mlx-lm 4-bit quantized]
    D -->|mlx_lm.server| E[OpenAI-Compatible API]
    E -->|guidellm| F[Throughput & Latency Report]
```

---

## Getting Started

### 1. Prerequisites
Ensure you have Xcode Command Line Tools installed:
```bash
xcode-select --install
```

### 2. Environment Setup
The project uses `uv` for fast, reproducible Python environment management.

```bash
# Create the virtual environment
uv venv --python 3.12
source .venv/bin/activate

# Install the project and all dependencies
uv pip install -e .
```

---

## Lab 1: Compression and Evaluation

In this lab, we compress a model and measure the accuracy impact. We use a tiny but powerful model (`Qwen2.5-0.5B-Instruct`, ~1GB download size) so that operations complete in seconds.

### Step 1: Quantize the Model to FP8
We use `llmcompressor`'s data-free dynamic FP8 modifier. Since PyTorch has a known bug calling memory-cleaning operations on macOS MPS, we monkey-patch PyTorch to run the quantization on CPU. Because the model is small, this is extremely fast.

```bash
python prepare_model.py
```
*Observe the terminal output and notice the final model size reduction on disk (should be around 600MB).*

### Step 2: Evaluate Accuracy using `lm-eval`
We evaluate the math capabilities of both the base and quantized models on a 20-sample limit of the GSM8K dataset. This script runs on the M4 Max GPU (`mps`) using a monkey-patch to bypass PyTorch's empty-cache allocator bug.

```bash
chmod +x evaluate_accuracy.sh
./evaluate_accuracy.sh
```
*Compare the final exact-match accuracy metrics printed. In many cases, FP8 retains 95-100% of the base model's accuracy while saving substantial memory!*

---

## Lab 2: Native GPU Serving and Benchmarking

In this lab, we convert the model to 4-bit MLX format, host it as an OpenAI-compatible API server, and run a load benchmark.

### Step 1: Start the MLX GPU Server
This script will convert the Hugging Face model to 4-bit MLX format (using `mlx_lm.convert`) if not already present, and spin up a local server on port 8000.

```bash
chmod +x serve_mlx.sh
./serve_mlx.sh
```
*Leave this terminal window running as it hosts the API.*

### Step 2: Benchmark the Server under Load
In a **new terminal tab or window** (activate the virtual environment: `source .venv/bin/activate`), run the `guidellm` benchmark:

```bash
chmod +x run_guidellm.sh
./run_guidellm.sh
```
*This simulates concurrent user traffic and outputs a performance report detailing:*
- **Throughput**: Tokens generated per second (should be very high on M4 Max!)
- **TTFT (Time-To-First-Token)**: Latency before the first word appears.
- **ITL (Inter-Token Latency)**: Latency between consecutive tokens.
- **Report File**: Saved to `benchmarks.json`.

---

## Key Takeaways

1. **Quantization is Crucial**: Quantizing to FP8 or 4-bit shrinks the model size by 50% to 75%, allowing much larger models (e.g., 8B, 14B, 32B) to fit comfortably in unified memory.
2. **Evaluations Protect Quality**: Using `lm-eval` allows you to establish regression baselines so you can confidently deploy compressed models without breaking user-facing accuracy.
3. **MLX on macOS**: For Apple Silicon, native MLX-LM serves models with extreme memory bandwidth and GPU acceleration, making it the superior serving option on Mac hardware.
4. **Capacity Planning**: Tools like `guidellm` help you plan hardware sizing by simulating production-like load.
