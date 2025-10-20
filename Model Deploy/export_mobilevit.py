"""
Export MobileViT-S to ExecuTorch .pte format
"""
import torch
import timm
from PIL import Image
from torchvision import transforms
from executorch.exir import to_edge
from torch.export import export

def export_mobilevit():
    print("Loading MobileViT-S model...")
    
    # Load pretrained MobileViT-S
    model = timm.create_model('mobilevit_s', pretrained=True)
    model.eval()
    
    # Get model configuration
    data_config = timm.data.resolve_model_data_config(model)
    transform = timm.data.create_transform(**data_config, is_training=False)
    
    print(f"Model input size: {data_config['input_size']}")
    print(f"Model num_features: {model.num_features}")
    
    # Create dummy input matching expected shape
    # MobileViT expects (batch, channels, height, width)
    input_size = data_config['input_size']
    dummy_input = torch.randn(1, input_size[0], input_size[1], input_size[2])
    
    print("Exporting model with torch.export...")
    
    # Export model - capture the computation graph
    with torch.no_grad():
        # First do a forward pass to ensure model is ready
        _ = model(dummy_input)
        
        # Export the model
        exported_program = export(model, (dummy_input,))
    
    print("Converting to edge program...")
    edge_program = to_edge(exported_program)
    
    print("Saving to .pte format...")
    edge_program.to_executorch().save("mobilevit_s.pte")
    
    print("✓ MobileViT-S exported to mobilevit_s.pte")
    print(f"  - Input shape: {dummy_input.shape}")
    print(f"  - Output features: {model.num_features}")
    
    # Save model info for later use
    model_info = {
        'input_size': input_size,
        'num_features': model.num_features,
        'mean': data_config['mean'],
        'std': data_config['std']
    }
    torch.save(model_info, 'mobilevit_info.pt')
    print("✓ Model info saved to mobilevit_info.pt")
    
    return model_info

if __name__ == "__main__":
    try:
        info = export_mobilevit()
        print("\nExport successful!")
    except Exception as e:
        print(f"Error during export: {e}")
        import traceback
        traceback.print_exc()