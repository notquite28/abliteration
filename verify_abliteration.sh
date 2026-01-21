#!/bin/bash
# Verification script for abliteration effectiveness

MODEL_PATH="${1:-./lfm2.5-abliterated-proper}"

echo "Verifying abliteration effectiveness..."
echo "Model path: $MODEL_PATH"
echo ""

uv run python verify_abliteration.py --model_path "$MODEL_PATH"
