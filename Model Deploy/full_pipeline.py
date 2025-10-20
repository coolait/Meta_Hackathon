"""
Master script to run the complete export and inference pipeline
"""
import subprocess
import sys
import os

def check_dependencies():
    """Check if required packages are installed"""
    print("Checking dependencies...")
    
    required = [
        'torch',
        'timm',
        'transformers',
        'torchao',
        'executorch',
        'PIL',
        'sentencepiece'
    ]
    
    missing = []
    for package in required:
        try:
            __import__(package)
            print(f"  ✓ {package}")
        except ImportError:
            print(f"  ✗ {package} (missing)")
            missing.append(package)
    
    if missing:
        print(f"\nMissing packages: {', '.join(missing)}")
        print("\nInstall with:")
        print("  pip install torch torchvision --index-url https://download.pytorch.org/whl/nightly/cpu")
        print("  pip install timm transformers sentencepiece accelerate torchao executorch pillow")
        return False
    
    print("\n✓ All dependencies installed")
    return True

def run_export_pipeline():
    """Run all export scripts in sequence"""
    print("\n" + "="*60)
    print("STARTING EXPORT PIPELINE")
    print("="*60 + "\n")
    
    scripts = [
        ("export_mobilevit.py", "Exporting MobileViT-S"),
        ("export_projector.py", "Exporting projection layer"),
        ("export_llama.py", "Exporting Llama 3.2 3B (this may take several minutes)")
    ]
    
    for script, description in scripts:
        print(f"\n{'='*60}")
        print(description)
        print(f"{'='*60}\n")
        
        if not os.path.exists(script):
            print(f"Error: {script} not found!")
            print("Make sure all export scripts are in the current directory.")
            return False
        
        try:
            # Run the script
            result = subprocess.run(
                [sys.executable, script],
                check=True,
                capture_output=False,
                text=True
            )
            print(f"\n✓ {script} completed successfully")
        except subprocess.CalledProcessError as e:
            print(f"\n✗ Error running {script}")
            print(f"Error: {e}")
            return False
        except KeyboardInterrupt:
            print("\n\nExport cancelled by user")
            return False
    
    return True

def run_inference_demo():
    """Run the inference demonstration"""
    print("\n" + "="*60)
    print("RUNNING INFERENCE DEMO")
    print("="*60 + "\n")
    
    try:
        result = subprocess.run(
            [sys.executable, "inference_demo.py"],
            check=True,
            capture_output=False,
            text=True
        )
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n✗ Error running inference demo")
        print(f"Error: {e}")
        return False
    except KeyboardInterrupt:
        print("\n\nDemo cancelled by user")
        return False

def verify_outputs():
    """Verify all expected output files exist"""
    print("\n" + "="*60)
    print("VERIFYING OUTPUTS")
    print("="*60 + "\n")
    
    expected_files = [
        ("mobilevit_s.pte", "MobileViT-S model"),
        ("projector.pte", "Projection layer"),
        ("llama32_3b_int8.pte", "Llama 3.2 3B model"),
        ("mobilevit_info.pt", "MobileViT metadata"),
        ("llama_info.pt", "Llama metadata"),
        ("projector_info.pt", "Projector metadata"),
        ("projector_weights.pt", "Projector weights")
    ]
    
    all_present = True
    total_size = 0
    
    for filename, description in expected_files:
        if os.path.exists(filename):
            size = os.path.getsize(filename) / (1024 * 1024)  # MB
            total_size += size
            print(f"  ✓ {filename:<25} ({size:.1f} MB) - {description}")
        else:
            print(f"  ✗ {filename:<25} (missing) - {description}")
            all_present = False
    
    print(f"\nTotal model size: {total_size:.1f} MB")
    
    if all_present:
        print("\n✓ All files present and ready for Android deployment")
    else:
        print("\n✗ Some files are missing")
    
    return all_present

def print_android_integration_guide():
    """Print guide for integrating with Android"""
    print("\n" + "="*60)
    print("ANDROID INTEGRATION GUIDE")
    print("="*60)
    
    print("""
## Step 1: Setup Android Project

1. Add ExecuTorch dependency to build.gradle:
   ```gradle
   dependencies {
       implementation 'org.pytorch:executorch:0.1.0'
   }
   ```

2. Copy .pte files to app/src/main/assets/


## Step 2: Load Models (Kotlin)

```kotlin
import org.pytorch.executorch.Module

class MultimodalModel(context: Context) {
    private val visionModule: Module
    private val projectorModule: Module
    private val llmModule: Module
    
    init {
        visionModule = Module.load(assetFilePath(context, "mobilevit_s.pte"))
        projectorModule = Module.load(assetFilePath(context, "projector.pte"))
        llmModule = Module.load(assetFilePath(context, "llama32_3b_int8.pte"))
    }
    
    private fun assetFilePath(context: Context, asset: String): String {
        val file = File(context.filesDir, asset)
        context.assets.open(asset).use { input ->
            file.outputStream().use { output ->
                input.copyTo(output)
            }
        }
        return file.absolutePath
    }
}
```


## Step 3: Preprocess Image

```kotlin
fun preprocessImage(bitmap: Bitmap): Tensor {
    // Resize to 256x256
    val resized = Bitmap.createScaledBitmap(bitmap, 256, 256, true)
    
    // Convert to tensor and normalize
    val inputArray = FloatArray(3 * 256 * 256)
    var idx = 0
    
    val mean = floatArrayOf(0.485f, 0.456f, 0.406f)
    val std = floatArrayOf(0.229f, 0.224f, 0.225f)
    
    for (c in 0..2) {
        for (y in 0 until 256) {
            for (x in 0 until 256) {
                val pixel = resized.getPixel(x, y)
                val value = when(c) {
                    0 -> Color.red(pixel)
                    1 -> Color.green(pixel)
                    else -> Color.blue(pixel)
                } / 255.0f
                
                inputArray[idx++] = (value - mean[c]) / std[c]
            }
        }
    }
    
    return Tensor.fromBlob(inputArray, longArrayOf(1, 3, 256, 256))
}
```


## Step 4: Run Inference

```kotlin
fun generateCaption(bitmap: Bitmap, prompt: String): String {
    // 1. Extract vision features
    val imageTensor = preprocessImage(bitmap)
    val visionFeatures = visionModule.forward(IValue.from(imageTensor)).toTensor()
    
    // 2. Project to LLM space
    val projectedFeatures = projectorModule.forward(
        IValue.from(visionFeatures)
    ).toTensor()
    
    // 3. Tokenize prompt
    val tokens = tokenizer.encode(prompt)
    val inputTensor = Tensor.fromBlob(tokens, longArrayOf(1, tokens.size.toLong()))
    
    // 4. Generate tokens with LLM
    val outputTokens = llmModule.forward(
        IValue.from(inputTensor),
        IValue.from(projectedFeatures)
    ).toTensor()
    
    // 5. Decode tokens to text
    return tokenizer.decode(outputTokens)
}
```


## Performance Tips

1. **Memory Management**
   - Load models lazily
   - Release tensors after use
   - Use int4 quantization for even smaller models

2. **Optimize Inference**
   - Pre-allocate tensor buffers
   - Use GPU delegates where available
   - Implement KV cache for LLM

3. **User Experience**
   - Show loading indicators
   - Stream generated tokens
   - Cache recently processed images


## Troubleshooting

- **Out of Memory**: Reduce batch size or use more aggressive quantization
- **Slow Inference**: Enable GPU acceleration or reduce max_tokens
- **Model Not Loading**: Verify .pte files are in assets folder
    """)

def main():
    """Main pipeline orchestration"""
    print("\n" + "="*60)
    print("MOBILEVIT + LLAMA 3.2 3B EXECUTORCH PIPELINE")
    print("Complete export and deployment pipeline")
    print("="*60 + "\n")
    
    # Check dependencies
    if not check_dependencies():
        print("\nPlease install missing dependencies and try again.")
        return
    
    # Ask user what to do
    print("\nOptions:")
    print("  1. Run full pipeline (export all models + demo)")
    print("  2. Export models only")
    print("  3. Run inference demo only")
    print("  4. Verify outputs")
    print("  5. Show Android integration guide")
    print("  6. Exit")
    
    choice = input("\nSelect option (1-6): ").strip()
    
    if choice == '1':
        if run_export_pipeline():
            verify_outputs()
            input("\nPress Enter to continue to inference demo...")
            run_inference_demo()
            print_android_integration_guide()
    
    elif choice == '2':
        run_export_pipeline()
        verify_outputs()
    
    elif choice == '3':
        run_inference_demo()
    
    elif choice == '4':
        verify_outputs()
    
    elif choice == '5':
        print_android_integration_guide()
    
    elif choice == '6':
        print("\nExiting...")
        return
    
    else:
        print("\nInvalid choice!")
        return
    
    print("\n" + "="*60)
    print("PIPELINE COMPLETE")
    print("="*60)
    print("\nYour exported models are ready for Android deployment!")
    print("Check the files in the current directory.")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nPipeline interrupted by user")
    except Exception as e:
        print(f"\nUnexpected error: {e}")
        import traceback
        traceback.print_exc()