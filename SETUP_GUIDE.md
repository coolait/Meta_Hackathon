# Setup Guide - Vision-LLM ExecuTorch Export

## Current Status

✅ **All Python scripts created successfully:**
- `Model Deploy/export_mobilevit.py` - Export MobileViT-S vision model
- `Model Deploy/export_llama.py` - Export Llama 3.2 3B with int8 quantization
- `Model Deploy/export_projector.py` - Export vision-to-LLM projection layer
- `Demo/inference_demo.py` - Demonstration of vision-to-text pipeline
- `run_all_exports.py` - Master script to run all exports
- `README.md` - Complete documentation

## Environment Issues Detected

⚠️ **Compatibility problems** with current environment:
1. **NumPy version mismatch**: NumPy 2.3.4 incompatible with PyTorch 2.9.0
2. **TorchVision error**: `operator torchvision::nms does not exist`
3. **ExecuTorch compatibility**: Missing quantized_decomposed operators

## Recommended Setup (Fresh Environment)

### Step 1: Create Clean Virtual Environment
```bash
# Remove existing venv
rm -rf venv  # or manually delete on Windows

# Create fresh venv
python -m venv venv

# Activate
.\venv\Scripts\Activate.ps1  # Windows PowerShell
# or
source venv/bin/activate  # Linux/Mac
```

### Step 2: Install Compatible Dependencies
```bash
# Downgrade NumPy for compatibility
pip install "numpy<2.0"

# Install PyTorch 2.9.0 (stable version)
pip install torch==2.9.0 torchvision==0.20.0 --index-url https://download.pytorch.org/whl/cpu

# Install vision and language libraries  
pip install timm transformers sentencepiece accelerate

# Install quantization tools
pip install torchao

# Install ExecuTorch
pip install executorch

# Install image processing
pip install Pillow
```

### Step 3: Set UTF-8 Encoding (Windows)
```powershell
$env:PYTHONIOENCODING="utf-8"
```

### Step 4: Authenticate with HuggingFace (for Llama)
```bash
pip install huggingface-cli
huggingface-cli login
# Enter your HuggingFace token
```

## Running the Scripts

### Option 1: Run All Exports at Once
```bash
python run_all_exports.py
```

### Option 2: Run Individual Exports
```bash
cd "Model Deploy"

# 1. Export MobileViT-S (smallest, test first)
$env:PYTHONIOENCODING="utf-8"
python export_mobilevit.py

# 2. Export Projector (requires mobilevit_info.pt)
python export_projector.py

# 3. Export Llama 3.2 3B (largest, may take 10-20 min)
python export_llama.py
```

### Option 3: Run Demo
```bash
cd Demo
python inference_demo.py
```

## Expected Outputs

After successful export:

```
Model Deploy/
├── mobilevit_s.pte          (~20 MB)
├── projector.pte            (~15 MB)
├── llama32_3b_int8.pte      (~3 GB)
├── mobilevit_info.pt        (<1 MB)
├── llama_info.pt            (<1 MB)
├── projector_info.pt        (<1 MB)
└── projector_weights.pt     (~15 MB)
```

## Troubleshooting

### NumPy Error
```
Error: NumPy 1.x vs 2.x incompatibility
Solution: pip install "numpy<2.0"
```

### TorchVision NMS Error
```
Error: operator torchvision::nms does not exist
Solution: Reinstall matching versions
  pip install torch==2.9.0 torchvision==0.20.0 --index-url https://download.pytorch.org/whl/cpu
```

### Unicode/Charmap Error (Windows)
```
Error: 'charmap' codec can't encode character
Solution: Set UTF-8 encoding
  $env:PYTHONIOENCODING="utf-8"
```

### Out of Memory (Llama export)
```
Error: CUDA out of memory / RAM exhausted
Solution:
  - Close other applications
  - Use smaller model (Llama-3.2-1B)
  - Enable system swap/virtual memory
  - Export on machine with 16+ GB RAM
```

### HuggingFace Authentication Error
```
Error: Cannot access meta-llama/Llama-3.2-3B-Instruct
Solution:
  1. Create account at huggingface.co
  2. Request access to Llama 3.2 model
  3. Generate access token
  4. Run: huggingface-cli login
```

## Alternative: Use Docker (Recommended for Consistency)

```dockerfile
FROM python:3.12-slim

WORKDIR /app

# Install dependencies
RUN pip install "numpy<2.0" && \\
    pip install torch==2.9.0 torchvision==0.20.0 --index-url https://download.pytorch.org/whl/cpu && \\
    pip install timm transformers sentencepiece accelerate torchao executorch Pillow

COPY . .

CMD ["python", "run_all_exports.py"]
```

## Next Steps After Successful Export

1. **Verify exports**:
   ```bash
   ls -lh "Model Deploy"/*.pte
   ```

2. **Test inference**:
   ```bash
   cd Demo
   python inference_demo.py
   ```

3. **Copy to Android**:
   - Copy `.pte` files to `app/src/main/assets/`
   - Implement Kotlin code from `README.md`

4. **Fine-tune projector** (optional):
   - Train on vision-language dataset
   - Re-export with trained weights

## Support

For issues:
- Check `README.md` for full documentation
- Review error messages in terminal
- Ensure HuggingFace authentication completed
- Verify ~10 GB free disk space
- Confirm 8+ GB RAM available (16+ GB recommended for Llama)

## Summary

✅ **Scripts Created**: All export and demo scripts ready
⚠️ **Environment**: Needs fresh setup with compatible versions
📝 **Documentation**: Complete README and guides provided
🎯 **Goal**: Export 3 models (.pte) for Android ExecuTorch runtime

