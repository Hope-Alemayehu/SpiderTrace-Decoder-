#!/bin/bash
# Reproduce all SpiderTrace-Decoder results from scratch

set -e

echo "=== SpiderTrace-Decoder: Full Reproduction ==="

echo "1/4 Installing dependencies..."
python -m venv .venv 2>/dev/null || true
source .venv/bin/activate 2>/dev/null || source .venv/Scripts/activate
pip install -r requirements.txt -q

PYTHON=python

echo "2/4 Generating datasets..."
$PYTHON -m data.generate \
    --distances 3 5 \
    --error_rates 0.001 0.005 0.01 0.03 0.05 0.1 \
    --n_samples 50000 \
    --output_dir data/datasets/

echo "3/4 Training decoders..."
$PYTHON -m decoder.train \
    --data_dir data/datasets/ \
    --distances 3 5 \
    --epochs 50 \
    --output_dir decoder/weights/

echo "4/4 Running benchmark and plotting..."
$PYTHON -m decoder.evaluate \
    --weight_dir decoder/weights/ \
    --output_dir results/

echo "=== Done. Results in results/ ==="
