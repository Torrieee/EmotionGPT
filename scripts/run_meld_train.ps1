# End-to-end: extract MELD -> manifest -> QLoRA train -> benchmark
# Usage: .\scripts\run_meld_train.ps1 [-MaxPerSplit 50] [-Config configs/train_local_5060.yaml]

param(
    [int]$MaxPerSplit = 50,
    [string]$Config = "configs/train_local_5060.yaml"
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$Tar = Join-Path $Root "data\meld\raw\MELD.Raw.tar.gz"
$Raw = Join-Path $Root "data\meld\raw\MELD.Raw"
$Target = 10878146150

if (-not (Test-Path $Tar) -or ((Get-Item $Tar).Length -lt ($Target - 1MB))) {
    $gb = if (Test-Path $Tar) { [math]::Round((Get-Item $Tar).Length / 1GB, 2) } else { 0 }
    throw "MELD.Raw.tar.gz incomplete ($gb GB / 10.13 GB). Run .\scripts\download_meld.ps1 first."
}

if (-not (Test-Path $Raw)) {
    Write-Host "Extracting MELD.Raw.tar.gz ..."
    tar -xzf $Tar -C (Join-Path $Root "data\meld\raw")
}

Write-Host "Building manifest (max $MaxPerSplit per split) ..."
python scripts/prepare_meld.py --meld-root $Raw --max-per-split $MaxPerSplit

Write-Host "Starting QLoRA training with $Config ..."
python -m emotiongpt.training.train_adapter --config $Config

Write-Host "Running test benchmark ..."
python experiments/run_benchmark.py --split test

Write-Host "Done."
