# MobileViT + Llama 3.2 3B ExecuTorch Pipeline

Export vision and language models to ExecuTorch `.pte` format for Android deployment.

## Overview

This project exports:
1. **MobileViT-S** - Lightweight vision model (640 features)
2. **Llama 3.2 3B** - Language model with int8 quantization  
3. **Projection Layer** - Maps vision embeddings to LLM hidden space

All models are exported to `.pte` format for use with ExecuTorch runtime on Android.

## Requirements

```bash
# Install PyTorch nightly (required for torch.export)
pip install torch torchvision --index-url https://download.pytorch.org/whl/nightly/cpu

# Install vision and language model libraries
pip install timm transformers sentencepiece accelerate

# Install quantization and export tools
pip install torchao executorch

# Image processing
pip install Pillow
```

Or install from requirements.txt:
```bash
pip install -r requirements.txt
```

## Quick Start

### Option 1: Run All Exports
```bash
python run_all_exports.py
```

### Option 2: Run Individual Exports
```bash
cd "Model Deploy"

# Export MobileViT-S
python export_mobilevit.py

# Export projection layer
python export_projector.py

# Export Llama 3.2 3B (requires HuggingFace authentication)
python export_llama.py
```

### Option 3: Run Inference Demo
```bash
cd Demo
python inference_demo.py
```

## Output Files

After running exports, you'll have:

| File | Description | Size |
|------|-------------|------|
| `mobilevit_s.pte` | Vision model | ~20 MB |
| `projector.pte` | Projection layer | ~15 MB |
| `llama32_3b_int8.pte` | Language model (int8) | ~3 GB |
| `mobilevit_info.pt` | Vision model metadata | <1 MB |
| `llama_info.pt` | LLM metadata | <1 MB |
| `projector_info.pt` | Projector metadata | <1 MB |
| `projector_weights.pt` | Projector weights | ~15 MB |

## Android Integration

### 1. Setup Android Project

Add ExecuTorch dependency to `build.gradle`:
```gradle
dependencies {
    implementation 'org.pytorch:executorch:0.1.0'
}
```

### 2. Copy Models to Assets

Copy `.pte` files to `app/src/main/assets/`:
- mobilevit_s.pte
- projector.pte  
- llama32_3b_int8.pte

### 3. Load Models in Kotlin

```kotlin
import org.pytorch.executorch.Module

class VisionLLMModel(context: Context) {
    private val visionModule = Module.load(assetFilePath(context, "mobilevit_s.pte"))
    private val projectorModule = Module.load(assetFilePath(context, "projector.pte"))
    private val llmModule = Module.load(assetFilePath(context, "llama32_3b_int8.pte"))
    
    fun processImage(bitmap: Bitmap): String {
        // 1. Extract vision features
        val visionFeatures = visionModule.forward(IValue.from(preprocessImage(bitmap))).toTensor()
        
        // 2. Project to LLM space
        val projected = projectorModule.forward(IValue.from(visionFeatures)).toTensor()
        
        // 3. Generate text with LLM
        val output = llmModule.forward(IValue.from(inputTokens), IValue.from(projected)).toTensor()
        
        return decodeTokens(output)
    }
}
```

## Architecture

```
Image (RGB) 
    ↓
[MobileViT-S]  →  640-dim features
    ↓
[Projector]  →  3072-dim embeddings
    ↓
[Llama 3.2 3B]  →  Text tokens
    ↓
Generated Caption
```

## Notes

- **Llama Model**: Requires HuggingFace authentication (`huggingface-cli login`)
- **Memory**: Llama 3.2 3B requires ~3-4 GB RAM even with int8 quantization
- **Projector**: Randomly initialized - fine-tune on vision-language pairs for production
- **Platform**: Optimized for CPU inference; GPU acceleration available on Android

## Troubleshooting

**Unicode errors on Windows:**
```bash
set PYTHONIOENCODING=utf-8
python export_mobilevit.py
```

**Out of memory:**
- Use smaller batch sizes
- Enable swap/virtual memory
- Consider int4 quantization for Llama

**Model not loading:**
- Verify PyTorch nightly is installed
- Check HuggingFace authentication
- Ensure sufficient disk space (~10 GB)

## License

MIT License - see individual model licenses for MobileViT and Llama 3.2

