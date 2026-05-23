# Reproduce all SpiderTrace-Decoder results from scratch
$ErrorActionPreference = "Stop"

Write-Host "=== SpiderTrace-Decoder: Full Reproduction ===" -ForegroundColor Cyan

Write-Host "1/4 Installing dependencies..." -ForegroundColor Yellow
if (-not (Test-Path ".venv")) {
    python -m venv .venv
}
.\.venv\Scripts\pip install -r requirements.txt -q

Write-Host "2/4 Generating datasets..." -ForegroundColor Yellow
.\.venv\Scripts\python -m data.generate `
    --distances 3 5 `
    --error_rates 0.001 0.005 0.01 0.03 0.05 0.1 `
    --n_samples 50000 `
    --output_dir data/datasets/

Write-Host "3/4 Training decoders..." -ForegroundColor Yellow
.\.venv\Scripts\python -m decoder.train `
    --data_dir data/datasets/ `
    --distances 3 5 `
    --epochs 50 `
    --output_dir decoder/weights/

Write-Host "4/4 Running benchmark and plotting..." -ForegroundColor Yellow
.\.venv\Scripts\python -m decoder.evaluate `
    --weight_dir decoder/weights/ `
    --output_dir results/

Write-Host "=== Done. Results in results/ ===" -ForegroundColor Cyan
