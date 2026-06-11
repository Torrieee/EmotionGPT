# Try real HuggingFace backbones (ViViT/WavLM/Text; Qwen if GPU+memory allow).
# Usage: .\scripts\run_pretrained.ps1

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

Write-Host "Installing optional deps..."
conda run -n emotiongpt pip install transformers peft accelerate -q

Write-Host "Running pipeline with configs/pretrained.yaml ..."
$env:PYTHONIOENCODING = "utf-8"
conda run -n emotiongpt python demo/run_pipeline.py --profile happy --config configs/pretrained.yaml

Write-Host "Done. If encoder load failed, check console for fallback messages."
