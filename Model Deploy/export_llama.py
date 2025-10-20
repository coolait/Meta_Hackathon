"""
Export Llama 3.2 3B Instruct with int8 quantization to ExecuTorch .pte format
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
try:
    from torchao.quantization import quantize_, int8_weight_only
    HAS_TORCHAO = True
except ImportError:
    HAS_TORCHAO = False
    print("Warning: torchao not available, will export without quantization")
from executorch.exir import to_edge
from torch.export import export

def export_llama():
    print("Loading Llama 3.2 3B Instruct model...")
    
    model_name = "meta-llama/Llama-3.2-3B-Instruct"
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    # Load model with float32 precision
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float32,
        device_map="cpu",
        low_cpu_mem_usage=True
    )
    model.eval()
    
    print(f"Model config:")
    print(f"  - Hidden size: {model.config.hidden_size}")
    print(f"  - Vocab size: {model.config.vocab_size}")
    print(f"  - Num layers: {model.config.num_hidden_layers}")
    
    # Apply int8 quantization if available
    if HAS_TORCHAO:
        print("\nApplying int8 quantization...")
        try:
            quantize_(model, int8_weight_only())
            print("Quantization complete. Model size reduced significantly.")
        except Exception as e:
            print(f"Warning: Quantization failed ({e}), continuing without quantization")
    else:
        print("\nSkipping quantization (torchao not available)")
    
    # Create dummy input for export
    # For text generation, we need input_ids and attention_mask
    dummy_input_ids = torch.randint(0, model.config.vocab_size, (1, 32))
    dummy_attention_mask = torch.ones(1, 32, dtype=torch.long)
    
    print("\nPreparing model for export...")
    
    # Note: Exporting full Llama model is complex due to KV cache and dynamic shapes
    # For production, consider using ExecuTorch's built-in Llama export utilities
    # This is a simplified version
    
    class LlamaWrapper(torch.nn.Module):
        """Wrapper to make Llama export-friendly"""
        def __init__(self, model):
            super().__init__()
            self.model = model
        
        def forward(self, input_ids, attention_mask):
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                return_dict=False
            )
            return outputs[0]  # Return logits only
    
    wrapped_model = LlamaWrapper(model)
    wrapped_model.eval()
    
    print("Exporting model...")
    
    with torch.no_grad():
        # Test forward pass
        _ = wrapped_model(dummy_input_ids, dummy_attention_mask)
        
        # Export
        exported_program = export(
            wrapped_model,
            (dummy_input_ids, dummy_attention_mask)
        )
    
    print("Converting to edge program...")
    edge_program = to_edge(exported_program)
    
    print("Saving to .pte format...")
    edge_program.to_executorch().save("llama32_3b_int8.pte")
    
    print("✓ Llama 3.2 3B exported to llama32_3b_int8.pte")
    
    # Save model info
    model_info = {
        'hidden_size': model.config.hidden_size,
        'vocab_size': model.config.vocab_size,
        'num_layers': model.config.num_hidden_layers,
        'pad_token_id': tokenizer.pad_token_id or 0,
        'eos_token_id': tokenizer.eos_token_id
    }
    torch.save(model_info, 'llama_info.pt')
    print("✓ Model info saved to llama_info.pt")
    
    # Save tokenizer
    tokenizer.save_pretrained("tokenizer")
    print("✓ Tokenizer saved to tokenizer/")
    
    return model_info

if __name__ == "__main__":
    try:
        info = export_llama()
        print("\nExport successful!")
        print("\nNote: For production Llama deployment on mobile, consider using:")
        print("  - ExecuTorch's optimized Llama runner")
        print("  - Proper KV cache management")
        print("  - Model sharding for memory efficiency")
    except Exception as e:
        print(f"Error during export: {e}")
        import traceback
        traceback.print_exc()
        print("\nNote: You may need to authenticate with Hugging Face:")
        print("  huggingface-cli login")