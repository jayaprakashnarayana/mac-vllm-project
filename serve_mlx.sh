#!/bin/bash
# Exit on error
set -e

# Path to the virtual environment bin directory
VENV_BIN=".venv/bin"
MODEL_ID="Qwen/Qwen2.5-0.5B-Instruct"
MLX_MODEL_DIR="./qwen2.5-0.5b-mlx-4bit"
PORT=8000

echo "=== Lab 2: Serving Model Natively on macOS GPU using mlx-lm ==="
echo "This script will convert the Hugging Face model to MLX format,"
echo "apply 4-bit quantization, and spin up an OpenAI-compatible API server."
echo ""

# 1. Convert and Quantize Model if not already present
if [ ! -d "$MLX_MODEL_DIR" ]; then
    echo "--- 1. Converting and Quantizing to 4-bit MLX format ---"
    echo "Running mlx_lm.convert to generate Apple-Silicon optimized weights..."
    $VENV_BIN/python -m mlx_lm.convert \
        --hf-path "$MODEL_ID" \
        -q --q-bits 4 \
        --mlx-path "$MLX_MODEL_DIR"
    echo "Conversion complete!"
    echo ""
else
    echo "--- MLX quantized model already exists at $MLX_MODEL_DIR ---"
fi

# 2. Serve the Model
echo "--- 2. Starting OpenAI-compatible API Server & UI ---"
echo "Serving model and Chat UI on http://localhost:$PORT"
echo "Press Ctrl+C to stop the server."
echo ""

$VENV_BIN/python chat_server.py
