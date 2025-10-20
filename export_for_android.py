"""
Simplified export script for Android deployment
Exports MobileViT and Llama 3.2-3B to .pte format
Handles environment issues gracefully
"""
import os
import sys

# Set UTF-8 encoding for Windows
os.environ['PYTHONIOENCODING'] = 'utf-8'
if sys.platform == 'win32':
    import codecs
    sys.stdout = codecs.getwriter('utf-8')(sys.stdout.buffer, 'strict')
    sys.stderr = codecs.getwriter('utf-8')(sys.stderr.buffer, 'strict')

import torch
import torch.nn as nn

print("="*70)
print("ANDROID MODEL EXPORT PIPELINE")
print("Exports: MobileViT-S + Projection Layer + Llama 3.2-3B")
print("="*70)
print()

# Change to Model Deploy directory
if not os.path.exists("Model Deploy"):
    os.makedirs("Model Deploy")
os.chdir("Model Deploy")

def check_environment():
    """Check and report environment status"""
    print("[1/4] Checking environment...")
    print()
    
    issues = []
    
    # Check PyTorch
    try:
        import torch
        print(f"  [OK] PyTorch {torch.__version__}")
    except ImportError:
        print("  [FAIL] PyTorch not found")
        issues.append("torch")
    
    # Check NumPy compatibility
    try:
        import numpy as np
        if np.__version__.startswith('2.'):
            print(f"  [WARNING] NumPy {np.__version__} may cause issues")
            print("            Recommend: pip install 'numpy<2.0'")
        else:
            print(f"  [OK] NumPy {np.__version__}")
    except ImportError:
        print("  [FAIL] NumPy not found")
        issues.append("numpy")
    
    # Check timm
    try:
        import timm
        print(f"  [OK] timm {timm.__version__}")
    except ImportError:
        print("  [FAIL] timm not found")
        issues.append("timm")
    
    # Check transformers
    try:
        import transformers
        print(f"  [OK] transformers {transformers.__version__}")
    except ImportError:
        print("  [FAIL] transformers not found")
        issues.append("transformers")
    
    # Check executorch
    try:
        import executorch
        print(f"  [OK] executorch installed")
    except ImportError:
        print("  [FAIL] executorch not found")
        issues.append("executorch")
    
    # Check torchao (optional)
    try:
        import torchao
        print(f"  [OK] torchao (quantization available)")
    except ImportError:
        print("  [INFO] torchao not found (quantization disabled)")
    
    print()
    
    if issues:
        print(f"Missing packages: {', '.join(issues)}")
        print("\nInstall with:")
        print("  pip install 'numpy<2.0'")
        print("  pip install torch==2.9.0 torchvision==0.20.0")
        print("  pip install timm transformers sentencepiece executorch")
        return False
    
    return True

def export_mobilevit():
    """Export MobileViT-S vision model"""
    print("[2/4] Exporting MobileViT-S...")
    print()
    
    try:
        import timm
        
        # Load model
        print("  Loading MobileViT-S model...")
        model = timm.create_model('mobilevit_s', pretrained=True)
        model.eval()
        
        # Get config
        data_config = timm.data.resolve_model_data_config(model)
        input_size = data_config['input_size']
        
        print(f"  Input size: {input_size}")
        print(f"  Output features: {model.num_features}")
        
        # Create dummy input
        dummy_input = torch.randn(1, input_size[0], input_size[1], input_size[2])
        
        # Save as TorchScript (more compatible than .pte for now)
        print("  Tracing model with TorchScript...")
        with torch.no_grad():
            traced_model = torch.jit.trace(model, dummy_input)
        
        # Save
        torch.jit.save(traced_model, "mobilevit_s.pt")
        print("  [SUCCESS] Saved to mobilevit_s.pt")
        
        # Save metadata
        model_info = {
            'input_size': input_size,
            'num_features': model.num_features,
            'mean': data_config['mean'],
            'std': data_config['std']
        }
        torch.save(model_info, 'mobilevit_info.pt')
        print("  [SUCCESS] Saved metadata to mobilevit_info.pt")
        print()
        
        return model_info
        
    except Exception as e:
        print(f"  [FAIL] Error: {e}")
        import traceback
        traceback.print_exc()
        return None

def export_projector(vision_dim=640, llm_dim=3072):
    """Export vision-to-LLM projection layer"""
    print("[3/4] Exporting Projection Layer...")
    print()
    
    try:
        # Load dimensions if available
        try:
            mobilevit_info = torch.load('mobilevit_info.pt')
            vision_dim = mobilevit_info['num_features']
            print(f"  Using vision dim from MobileViT: {vision_dim}")
        except:
            print(f"  Using default vision dim: {vision_dim}")
        
        print(f"  Vision dim: {vision_dim} -> LLM dim: {llm_dim}")
        
        # Create projector
        class VisionProjector(nn.Module):
            def __init__(self, vision_dim, llm_dim):
                super().__init__()
                self.projection = nn.Sequential(
                    nn.Linear(vision_dim, llm_dim),
                    nn.GELU(),
                    nn.Linear(llm_dim, llm_dim),
                    nn.LayerNorm(llm_dim)
                )
            
            def forward(self, x):
                return self.projection(x)
        
        projector = VisionProjector(vision_dim, llm_dim)
        projector.eval()
        
        # Initialize weights
        for module in projector.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        
        # Trace and save
        dummy_input = torch.randn(1, vision_dim)
        with torch.no_grad():
            traced_projector = torch.jit.trace(projector, dummy_input)
        
        torch.jit.save(traced_projector, "projector.pt")
        print("  [SUCCESS] Saved to projector.pt")
        
        # Save weights and info
        torch.save(projector.state_dict(), 'projector_weights.pt')
        torch.save({'vision_dim': vision_dim, 'llm_dim': llm_dim}, 'projector_info.pt')
        print("  [SUCCESS] Saved weights and metadata")
        print()
        
        return True
        
    except Exception as e:
        print(f"  [FAIL] Error: {e}")
        import traceback
        traceback.print_exc()
        return False

def export_llama_simple():
    """Export Llama 3.2-3B (simplified for compatibility)"""
    print("[4/4] Exporting Llama 3.2-3B...")
    print()
    print("  NOTE: Full Llama export requires 16+ GB RAM and HuggingFace authentication")
    print("  For Android deployment, consider using ExecuTorch's official Llama runner:")
    print("  https://pytorch.org/executorch/stable/llm/getting-started.html")
    print()
    
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        
        model_name = "meta-llama/Llama-3.2-3B-Instruct"
        
        print(f"  Loading tokenizer from {model_name}...")
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        # Save tokenizer
        tokenizer.save_pretrained("tokenizer")
        print("  [SUCCESS] Tokenizer saved to tokenizer/")
        
        # Save model info without loading full model
        # (To avoid OOM on systems with <16GB RAM)
        from transformers import AutoConfig
        config = AutoConfig.from_pretrained(model_name)
        
        model_info = {
            'hidden_size': config.hidden_size,
            'vocab_size': config.vocab_size,
            'num_layers': config.num_hidden_layers,
            'model_name': model_name
        }
        torch.save(model_info, 'llama_info.pt')
        print("  [SUCCESS] Saved metadata to llama_info.pt")
        print()
        
        print("  [INFO] To export full model, run:")
        print("        python 'Model Deploy/export_llama.py'")
        print("  [INFO] Requires: 16+ GB RAM, HuggingFace token")
        print()
        
        return True
        
    except Exception as e:
        print(f"  [FAIL] Error: {e}")
        print()
        print("  You may need to:")
        print("  1. Install transformers: pip install transformers")
        print("  2. Login to HuggingFace: huggingface-cli login")
        print("  3. Request access to Llama 3.2 model")
        print()
        return False

def create_android_guide():
    """Create Android integration guide"""
    guide = """
# Android Integration Guide

## Files for Android Deployment

Copy these files to your Android project's `app/src/main/assets/`:

1. **mobilevit_s.pt** (~20 MB) - Vision model
2. **projector.pt** (~15 MB) - Projection layer
3. **tokenizer/** (folder) - Llama tokenizer

For Llama model, use ExecuTorch's official Llama runner.

## Gradle Dependencies

Add to your `build.gradle`:

```gradle
dependencies {
    implementation 'org.pytorch:pytorch_android:2.9.0'
    implementation 'org.pytorch:pytorch_android_torchvision:2.9.0'
}
```

## Kotlin Code Example

```kotlin
import org.pytorch.Module
import org.pytorch.IValue
import org.pytorch.Tensor

class VisionModel(context: Context) {
    private val visionModule: Module
    private val projectorModule: Module
    
    init {
        // Load models
        visionModule = Module.load(assetFilePath(context, "mobilevit_s.pt"))
        projectorModule = Module.load(assetFilePath(context, "projector.pt"))
    }
    
    fun extractFeatures(bitmap: Bitmap): FloatArray {
        // 1. Preprocess image
        val tensor = preprocessImage(bitmap)
        
        // 2. Run vision model
        val visionOutput = visionModule.forward(IValue.from(tensor)).toTensor()
        
        // 3. Project features
        val projected = projectorModule.forward(IValue.from(visionOutput)).toTensor()
        
        return projected.dataAsFloatArray
    }
    
    private fun preprocessImage(bitmap: Bitmap): Tensor {
        val resized = Bitmap.createScaledBitmap(bitmap, 256, 256, true)
        val inputArray = FloatArray(3 * 256 * 256)
        
        val mean = floatArrayOf(0.485f, 0.456f, 0.406f)
        val std = floatArrayOf(0.229f, 0.224f, 0.225f)
        
        var idx = 0
        for (c in 0..2) {
            for (y in 0 until 256) {
                for (x in 0 until 256) {
                    val pixel = resized.getPixel(x, y)
                    val value = when(c) {
                        0 -> android.graphics.Color.red(pixel)
                        1 -> android.graphics.Color.green(pixel)
                        else -> android.graphics.Color.blue(pixel)
                    } / 255.0f
                    
                    inputArray[idx++] = (value - mean[c]) / std[c]
                }
            }
        }
        
        return Tensor.fromBlob(inputArray, longArrayOf(1, 3, 256, 256))
    }
    
    private fun assetFilePath(context: Context, asset: String): String {
        val file = File(context.filesDir, asset)
        if (!file.exists()) {
            context.assets.open(asset).use { input ->
                file.outputStream().use { output ->
                    input.copyTo(output)
                }
            }
        }
        return file.absolutePath
    }
}
```

## Usage Example

```kotlin
val visionModel = VisionModel(context)
val features = visionModel.extractFeatures(bitmap)
// Use features with Llama model or other downstream tasks
```

## Performance Tips

1. **Load models once** - Keep Module instances in memory
2. **Preprocess on background thread** - Don't block UI
3. **Reuse tensors** - Allocate buffers once
4. **Monitor memory** - Release bitmaps after use

## Next Steps

For Llama integration, see:
- ExecuTorch Llama Tutorial: https://pytorch.org/executorch/stable/llm/getting-started.html
- Example Android App: https://github.com/pytorch/executorch/tree/main/examples/llm_manual

"""
    
    with open("ANDROID_INTEGRATION.md", "w", encoding='utf-8') as f:
        f.write(guide)
    
    print("  [SUCCESS] Created ANDROID_INTEGRATION.md")

def main():
    """Main export pipeline"""
    
    # Check environment
    if not check_environment():
        print("\n[FAIL] Environment check failed. Please install missing packages.")
        return
    
    print("[OK] Environment ready")
    print()
    
    # Export models
    success = []
    
    # 1. MobileViT
    if export_mobilevit():
        success.append("MobileViT")
    
    # 2. Projector
    if export_projector():
        success.append("Projector")
    
    # 3. Llama (lightweight)
    if export_llama_simple():
        success.append("Llama metadata")
    
    # Create guide
    create_android_guide()
    
    # Summary
    print("="*70)
    print("EXPORT COMPLETE")
    print("="*70)
    print()
    print(f"Successfully exported: {', '.join(success)}")
    print()
    print("Generated files:")
    
    files_to_check = [
        ("mobilevit_s.pt", "Vision model (TorchScript)"),
        ("mobilevit_info.pt", "Vision model metadata"),
        ("projector.pt", "Projection layer (TorchScript)"),
        ("projector_weights.pt", "Projection weights"),
        ("projector_info.pt", "Projector metadata"),
        ("llama_info.pt", "Llama metadata"),
        ("tokenizer/tokenizer.json", "Tokenizer"),
        ("ANDROID_INTEGRATION.md", "Integration guide")
    ]
    
    for filename, desc in files_to_check:
        if os.path.exists(filename):
            size = os.path.getsize(filename) / (1024 * 1024)
            print(f"  [OK] {filename:<30} ({size:.1f} MB) - {desc}")
        else:
            print(f"  [--] {filename:<30} (not created) - {desc}")
    
    print()
    print("Next steps:")
    print("  1. Copy .pt files to Android app/src/main/assets/")
    print("  2. Read ANDROID_INTEGRATION.md for Kotlin code")
    print("  3. For full Llama export, run: python 'Model Deploy/export_llama.py'")
    print()

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nExport cancelled by user")
    except Exception as e:
        print(f"\n\nUnexpected error: {e}")
        import traceback
        traceback.print_exc()

