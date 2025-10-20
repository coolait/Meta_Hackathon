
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

