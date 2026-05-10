# Lenovo Legion 5 (NVIDIA GPU) — Windows: training env for PhilCry / deepinfant
# Run from deepinfant in PowerShell:  .\scripts\setup_legion5_training.ps1
# If execution policy blocks:  Set-ExecutionPolicy -Scope CurrentUser RemoteSigned

$ErrorActionPreference = "Stop"
$Root = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $Root

$venv = if ($env:VENVDIR) { $env:VENVDIR } else { ".venv312" }

if (-not (Test-Path $venv)) {
    try {
        & py -3.12 -m venv $venv
    } catch {
        Write-Host "If 'py -3.12' failed, install Python 3.12 from python.org and retry."
        throw
    }
}

$pip = Join-Path $Root "$venv\Scripts\python.exe"
if (-not (Test-Path $pip)) {
    Write-Host "venv python not found at $pip"
    exit 1
}

& $pip -m pip install -U pip wheel

$idx = if ($env:TORCH_INDEX_URL) { $env:TORCH_INDEX_URL } else { "https://download.pytorch.org/whl/cu124" }
Write-Host "Installing torch/torchaudio from: $idx"
& $pip install torch torchaudio --index-url $idx

& $pip install -r (Join-Path $Root "requirements_laptop_no_torch.txt")

& $pip -c "import torch; print('torch:', torch.__version__); print('cuda_available:', torch.cuda.is_available()); print('device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)"

Write-Host ""
Write-Host "Next: cd cnn14 ; ..\$venv\Scripts\python.exe train.py --phase 3"
Write-Host "Copy checkpoints\, data\, and background_noise\ from your old machine first."
