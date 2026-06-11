# Download MELD annotations + raw videos for EmotionGPT
# Usage: .\scripts\download_meld.ps1

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$MeldDir = Join-Path $Root "data\meld"
$AnnDir = Join-Path $MeldDir "annotations"
$RawDir = Join-Path $MeldDir "raw"
New-Item -ItemType Directory -Force -Path $AnnDir, $RawDir | Out-Null

$Base = "https://raw.githubusercontent.com/declare-lab/MELD/master/data/MELD"
foreach ($f in @("train_sent_emo.csv", "dev_sent_emo.csv", "test_sent_emo.csv")) {
    $out = Join-Path $AnnDir $f
    if (-not (Test-Path $out)) {
        Write-Host "Downloading $f ..."
        Invoke-WebRequest -Uri "$Base/$f" -OutFile $out -UseBasicParsing
    } else {
        Write-Host "Exists: $f"
    }
}

$TarPath = Join-Path $RawDir "MELD.Raw.tar.gz"
$Extracted = Join-Path $RawDir "MELD.Raw"
if (-not (Test-Path $Extracted)) {
    if (-not (Test-Path $TarPath)) {
        Write-Host "Downloading MELD.Raw.tar.gz (~1.3GB, may take several minutes)..."
        $url = "https://huggingface.co/datasets/declare-lab/MELD/resolve/main/MELD.Raw.tar.gz"
        Invoke-WebRequest -Uri $url -OutFile $TarPath -UseBasicParsing
    }
    Write-Host "Extracting $TarPath ..."
    tar -xzf $TarPath -C $RawDir
} else {
    Write-Host "MELD.Raw already extracted."
}

Write-Host "MELD download complete."
Write-Host "  annotations: $AnnDir"
Write-Host "  videos:      $Extracted"
