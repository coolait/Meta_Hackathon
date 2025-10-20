# Quick Start Guide - Android Model Export

## Goal
Export **MobileViT-S** and **Llama 3.2-3B** models for Android deployment.

## One-Command Export

```bash
python export_for_android.py
```

This will:
1. ✅ Check your environment
2. ✅ Export MobileViT-S to `mobilevit_s.pt`
3. ✅ Export projection layer to `projector.pt`
4. ✅ Save Llama tokenizer and metadata
5. ✅ Create Android integration guide

## Output Files

After running, you'll have in `Model Deploy/`:

| File | Size | Purpose |
|------|------|---------|
| `mobilevit_s.pt` | ~20 MB | Vision model (TorchScript) |
| `projector.pt` | ~15 MB | Vision→LLM projection |
| `tokenizer/` | ~5 MB | Llama tokenizer |
| `mobilevit_info.pt` | <1 MB | Vision model metadata |
| `llama_info.pt` | <1 MB | LLM metadata |
| `ANDROID_INTEGRATION.md` | - | Kotlin code guide |

## Android Integration (3 Steps)

### 1. Copy files to Android
```
YourApp/
  app/
    src/
      main/
        assets/
          mobilevit_s.pt      ← Copy here
          projector.pt        ← Copy here
          tokenizer/          ← Copy folder
```

### 2. Add dependencies to `build.gradle`
```gradle
dependencies {
    implementation 'org.pytorch:pytorch_android:2.9.0'
    implementation 'org.pytorch:pytorch_android_torchvision:2.9.0'
}
```

### 3. Use in Kotlin
```kotlin
val visionModule = Module.load(assetFilePath(context, "mobilevit_s.pt"))
val projectorModule = Module.load(assetFilePath(context, "projector.pt"))

// Extract features from image
val tensor = preprocessImage(bitmap)
val visionFeatures = visionModule.forward(IValue.from(tensor)).toTensor()
val projected = projectorModule.forward(IValue.from(visionFeatures)).toTensor()
```

See `Model Deploy/ANDROID_INTEGRATION.md` for complete Kotlin code.

## Troubleshooting

### Environment Issues

If you get errors, first check your environment:

```bash
# Check Python version (need 3.8+)
python --version

# Check if in virtual environment
python -c "import sys; print(sys.prefix)"

# Install/fix dependencies
pip install "numpy<2.0"
pip install torch==2.9.0 torchvision==0.20.0
pip install timm transformers executorch
```

### Common Errors

**Error: "Import torch could not be resolved"**
- Solution: Select correct Python interpreter in VS Code/Cursor
- Command: Ctrl+Shift+P → "Python: Select Interpreter" → Choose `venv/Scripts/python.exe`

**Error: "NumPy version incompatible"**
- Solution: `pip install "numpy<2.0"`

**Error: "HuggingFace authentication required"**
- Solution: Only needed for full Llama export
- Commands:
  ```bash
  pip install huggingface-cli
  huggingface-cli login
  ```

**Error: "Out of memory"**
- Solution: The simplified script avoids loading full Llama (saves RAM)
- For full export: Need 16+ GB RAM, run `python "Model Deploy/export_llama.py"`

### Windows Unicode Errors

If you see charmap/encoding errors:

```powershell
$env:PYTHONIOENCODING="utf-8"
python export_for_android.py
```

## Alternative: Full Llama Export

For complete Llama 3.2-3B model (requires 16+ GB RAM):

```bash
cd "Model Deploy"
python export_llama.py
```

This creates `llama32_3b_int8.pte` (~3 GB) but requires:
- 16+ GB RAM
- HuggingFace authentication
- ~30 minutes export time

## What Gets Exported?

### MobileViT-S (Vision Model)
- **Input**: RGB image (256×256)
- **Output**: 640-dimensional feature vector
- **Format**: TorchScript (`.pt`)
- **Size**: ~20 MB
- **Use**: Extract visual features from images

### Projection Layer
- **Input**: 640-dim vision features
- **Output**: 3072-dim LLM embeddings
- **Format**: TorchScript (`.pt`)
- **Size**: ~15 MB
- **Use**: Bridge vision and language models

### Llama Metadata (Lightweight)
- **Tokenizer**: Encode/decode text
- **Config**: Model dimensions and settings
- **Size**: ~5 MB total
- **Use**: Text processing for Llama

## Architecture

```
Camera/Gallery
    ↓
[Preprocess] → 256×256 RGB tensor
    ↓
[MobileViT] → 640-dim features
    ↓
[Projector] → 3072-dim embeddings
    ↓
[Llama 3.2-3B] → Generated text
```

## Next Steps

1. ✅ Run `python export_for_android.py`
2. ✅ Copy `.pt` files to Android `assets/`
3. ✅ Implement Kotlin code from `ANDROID_INTEGRATION.md`
4. ✅ Test on Android device

## Resources

- **ExecuTorch Docs**: https://pytorch.org/executorch/
- **PyTorch Mobile**: https://pytorch.org/mobile/
- **Llama on Device**: https://pytorch.org/executorch/stable/llm/getting-started.html
- **Example Apps**: https://github.com/pytorch/executorch/tree/main/examples

## Support

For issues:
1. Check `ANDROID_INTEGRATION.md` for detailed Kotlin code
2. Verify environment with: `python export_for_android.py`
3. Check PyTorch version: `python -c "import torch; print(torch.__version__)"`
4. Ensure ~10 GB free disk space

