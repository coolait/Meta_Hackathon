# PowerShell script to fix common environment issues
# Run this if you encounter import errors or version conflicts

Write-Host "="*70 -ForegroundColor Cyan
Write-Host "FIXING PYTHON ENVIRONMENT FOR MODEL EXPORT" -ForegroundColor Cyan
Write-Host "="*70 -ForegroundColor Cyan
Write-Host ""

# Set UTF-8 encoding
Write-Host "[Step 1/6] Setting UTF-8 encoding..." -ForegroundColor Yellow
$env:PYTHONIOENCODING="utf-8"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
Write-Host "            Done!" -ForegroundColor Green
Write-Host ""

# Check if we're in a virtual environment
Write-Host "[Step 2/6] Checking virtual environment..." -ForegroundColor Yellow
if ($env:VIRTUAL_ENV) {
    Write-Host "            Already in venv: $env:VIRTUAL_ENV" -ForegroundColor Green
} else {
    if (Test-Path "venv") {
        Write-Host "            Activating existing venv..." -ForegroundColor Cyan
        .\venv\Scripts\Activate.ps1
        Write-Host "            Done!" -ForegroundColor Green
    } else {
        Write-Host "            No venv found. Run setup_environment.ps1 first" -ForegroundColor Red
        exit 1
    }
}
Write-Host ""

# Fix NumPy version
Write-Host "[Step 3/6] Fixing NumPy version..." -ForegroundColor Yellow
Write-Host "            Uninstalling NumPy 2.x..." -ForegroundColor Cyan
pip uninstall numpy -y 2>&1 | Out-Null
Write-Host "            Installing NumPy 1.x..." -ForegroundColor Cyan
pip install "numpy<2.0" --quiet
Write-Host "            Done!" -ForegroundColor Green
Write-Host ""

# Verify PyTorch
Write-Host "[Step 4/6] Verifying PyTorch installation..." -ForegroundColor Yellow
$torchVersion = python -c "import torch; print(torch.__version__)" 2>$null
if ($LASTEXITCODE -eq 0) {
    Write-Host "            PyTorch $torchVersion installed" -ForegroundColor Green
} else {
    Write-Host "            Installing PyTorch..." -ForegroundColor Cyan
    pip install torch==2.9.0 torchvision==0.20.0 --index-url https://download.pytorch.org/whl/cpu --quiet
    Write-Host "            Done!" -ForegroundColor Green
}
Write-Host ""

# Check all required packages
Write-Host "[Step 5/6] Verifying all dependencies..." -ForegroundColor Yellow
$packages = @{
    "torch" = "PyTorch"
    "torchvision" = "TorchVision"
    "timm" = "Timm (vision models)"
    "transformers" = "Transformers (Llama)"
    "executorch" = "ExecuTorch"
    "PIL" = "Pillow (image processing)"
}

$missing = @()
foreach ($pkg in $packages.Keys) {
    python -c "import $pkg" 2>$null
    if ($LASTEXITCODE -eq 0) {
        Write-Host "            [OK] $($packages[$pkg])" -ForegroundColor Green
    } else {
        Write-Host "            [MISSING] $($packages[$pkg])" -ForegroundColor Red
        $missing += $pkg
    }
}
Write-Host ""

# Install missing packages
if ($missing.Count -gt 0) {
    Write-Host "[Step 6/6] Installing missing packages..." -ForegroundColor Yellow
    
    foreach ($pkg in $missing) {
        Write-Host "            Installing $pkg..." -ForegroundColor Cyan
        if ($pkg -eq "PIL") {
            pip install Pillow --quiet
        } else {
            pip install $pkg --quiet
        }
    }
    Write-Host "            Done!" -ForegroundColor Green
} else {
    Write-Host "[Step 6/6] All packages installed!" -ForegroundColor Green
}
Write-Host ""

# Final verification
Write-Host "="*70 -ForegroundColor Cyan
Write-Host "ENVIRONMENT STATUS" -ForegroundColor Cyan
Write-Host "="*70 -ForegroundColor Cyan
Write-Host ""

# Test imports
python -c @"
import sys
print(f'Python: {sys.version.split()[0]}')

import numpy as np
print(f'NumPy: {np.__version__}')

import torch
print(f'PyTorch: {torch.__version__}')

try:
    import timm
    print(f'Timm: {timm.__version__}')
except:
    print('Timm: Not installed')

try:
    import transformers
    print(f'Transformers: {transformers.__version__}')
except:
    print('Transformers: Not installed')

try:
    import executorch
    print('ExecuTorch: Installed')
except:
    print('ExecuTorch: Not installed')
"@

Write-Host ""
Write-Host "="*70 -ForegroundColor Cyan
Write-Host "ENVIRONMENT READY!" -ForegroundColor Green
Write-Host "="*70 -ForegroundColor Cyan
Write-Host ""
Write-Host "Next steps:" -ForegroundColor Yellow
Write-Host "  python export_for_android.py" -ForegroundColor Cyan
Write-Host ""

