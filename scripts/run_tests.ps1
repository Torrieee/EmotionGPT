# Run EmotionGPT smoke tests using the conda 'emotiongpt' env.
# Avoids conflicts when a separate (venv) is also activated in the shell.
#
# Usage (from EmotionGPT/):
#   .\scripts\run_tests.ps1

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

Write-Host "Using conda env: emotiongpt"
conda run -n emotiongpt python tests/test_smoke.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
