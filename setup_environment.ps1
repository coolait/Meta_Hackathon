# PowerShell script to set up the environment for ExecuTorch exports
# Run this before running the export scripts

Write-Host "=" -NoNewline -ForegroundColor Cyan
Write-Host ("="*59) -ForegroundColor Cyan
Write-Host "SETTING UP EXECUTORCH EXPORT ENVIRONMENT" -ForegroundColor Cyan
Write-Host ("="*60) -ForegroundColor Cyan
Write-Host ""

# Set UTF-8 encoding
Write-Host "[1/6] Setting UTF-8 encoding..." -ForegroundColor Yellow
$env:PYTHONIOENCODING="utf-8"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
Write-Host "      Done!" -ForegroundColor Green
Write-Host ""

# Check if venv exists
Write-Host "[2/6] Checking virtual environment..." -ForegroundColor Yellow
if (Test-Path "venv") {
    Write-Host "      Virtual environment found" -ForegroundColor Green
} else {
    Write-Host "      Creating virtual environment..." -ForegroundColor Yellow
    python -m venv venv
    Write-Host "      Done!" -ForegroundColor Green
}
Write-Host ""

# Activate venv
Write-Host "[3/6] Activating virtual environment..." -ForegroundColor Yellow
.\venv\Scripts\Activate.ps1
Write-Host "      Done!" -ForegroundColor Green
Write-Host ""

# Upgrade pip
Write-Host "[4/6] Upgrading pip..." -ForegroundColor Yellow
python -m pip install --upgrade pip --quiet
Write-Host "      Done!" -ForegroundColor Green
Write-Host ""

# Install NumPy <2.0 first (compatibility)
Write-Host "[5/6] Installing NumPy <2.0..." -ForegroundColor Yellow
pip install "numpy<2.0" --quiet
Write-Host "      Done!" -ForegroundColor Green
Write-Host ""

# Install all other dependencies
Write-Host "[6/6] Installing dependencies (this may take several minutes)..." -ForegroundColor Yellow
Write-Host "      - PyTorch 2.9.0..." -ForegroundColor Cyan
pip install torch==2.9.0 torchvision==0.20.0 --index-url https://download.pytorch.org/whl/cpu --quiet

Write-Host "      - Vision libraries (timm)..." -ForegroundColor Cyan  
pip install timm --quiet

Write-Host "      - Language model libraries..." -ForegroundColor Cyan
pip install transformers sentencepiece accelerate --quiet

Write-Host "      - Quantization tools..." -ForegroundColor Cyan
pip install torchao --quiet

Write-Host "      - ExecuTorch..." -ForegroundColor Cyan
pip install executorch --quiet

Write-Host "      - Image processing..." -ForegroundColor Cyan
pip install Pillow --quiet

Write-Host "      Done!" -ForegroundColor Green
Write-Host ""

# Verify installations
Write-Host ("="*60) -ForegroundColor Cyan
Write-Host "VERIFYING INSTALLATIONS" -ForegroundColor Cyan
Write-Host ("="*60) -ForegroundColor Cyan
Write-Host ""

$packages = @("torch", "torchvision", "timm", "transformers", "executorch", "PIL")
foreach ($package in $packages) {
    try {
        python -c "import $package; print('$package')" 2>$null
        if ($LASTEXITCODE -eq 0) {
            Write-Host "[OK] $package" -ForegroundColor Green
        } else {
            Write-Host "[FAIL] $package" -ForegroundColor Red
        }
    } catch {
        Write-Host "[FAIL] $package" -ForegroundColor Red
    }
}

Write-Host ""
Write-Host ("="*60) -ForegroundColor Cyan
Write-Host "SETUP COMPLETE!" -ForegroundColor Green
Write-Host ("="*60) -ForegroundColor Cyan
Write-Host ""
Write-Host "Next steps:" -ForegroundColor Yellow
Write-Host "  1. Authenticate with HuggingFace (for Llama model):" -ForegroundColor White
Write-Host "     pip install huggingface-cli" -ForegroundColor Cyan
Write-Host "     huggingface-cli login" -ForegroundColor Cyan
Write-Host ""
Write-Host "  2. Run exports:" -ForegroundColor White
Write-Host "     python run_all_exports.py" -ForegroundColor Cyan
Write-Host ""
Write-Host "  3. Or run individual scripts:" -ForegroundColor White
Write-Host "     cd 'Model Deploy'" -ForegroundColor Cyan
Write-Host "     python export_mobilevit.py" -ForegroundColor Cyan
Write-Host "     python export_projector.py" -ForegroundColor Cyan
Write-Host "     python export_llama.py" -ForegroundColor Cyan
Write-Host ""

