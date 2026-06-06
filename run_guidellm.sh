#!/bin/bash
# Exit on error
set -e

# Path to the virtual environment bin directory
VENV_BIN=".venv/bin"
PORT=8000

echo "=== Lab 2: Benchmarking Served LLM using guidellm ==="
echo "This script will send load-test traffic to your local MLX server"
echo "to measure throughput (tokens/sec) and latency (TTFT, ITL)."
echo ""

# 1. Check if the server is running
echo "Checking if MLX API server is running on http://localhost:$PORT..."
if ! curl -s "http://localhost:$PORT/v1/models" > /dev/null; then
    echo "Error: MLX server does not appear to be running on port $PORT."
    echo "Please open a separate terminal tab/window, activate the virtual environment,"
    echo "and run: ./serve_mlx.sh"
    echo "Then try running this script again."
    exit 1
fi

echo "Success: Server detected!"
echo ""

# 2. Extract model name from server
MODEL_NAME=$(curl -s "http://localhost:$PORT/v1/models" | python3 -c "import sys, json; print(json.load(sys.stdin)['data'][0]['id'])" 2>/dev/null || echo "default")
echo "Detected model served: $MODEL_NAME"
echo ""

# 3. Run Benchmark
# We use a short run (15s max) with synthetic data for learning speed.
# You can customize these arguments for longer or more intensive tests.
echo "--- Running guideLLM benchmark ---"
$VENV_BIN/guidellm benchmark \
  --target "http://localhost:$PORT/v1" \
  --model "$MODEL_NAME" \
  --profile "throughput" \
  --rate 4 \
  --max-seconds 15 \
  --data "kind=synthetic_text,prompt_tokens=256,output_tokens=128" \
  --outputs "json,csv,html" \
  --output-dir "."

echo ""
echo "=== Benchmarking complete! ==="
echo "Results have been printed to stdout, and raw details are saved to 'benchmarks.json'."
