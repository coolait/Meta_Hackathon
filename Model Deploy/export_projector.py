"""
Create and export projection layer mapping vision features to LLM hidden space
"""
import torch
import torch.nn as nn
from executorch.exir import to_edge
from torch.export import export

class VisionProjector(nn.Module):
    """
    Projects vision model features to LLM hidden dimension.
    Includes layer norm for stability.
    """
    def __init__(self, vision_dim, llm_dim):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(vision_dim, llm_dim),
            nn.GELU(),
            nn.Linear(llm_dim, llm_dim),
            nn.LayerNorm(llm_dim)
        )
    
    def forward(self, vision_features):
        """
        Args:
            vision_features: (batch, vision_dim) or (batch, seq_len, vision_dim)
        Returns:
            projected_features: (batch, llm_dim) or (batch, seq_len, llm_dim)
        """
        return self.projection(vision_features)

def export_projector():
    print("Loading model configuration...")
    
    # Load saved model info
    try:
        mobilevit_info = torch.load('mobilevit_info.pt')
        llama_info = torch.load('llama_info.pt')
    except FileNotFoundError:
        print("Error: Run export_mobilevit.py and export_llama.py first!")
        print("Using default dimensions for demonstration...")
        mobilevit_info = {'num_features': 640}  # MobileViT-S default
        llama_info = {'hidden_size': 3072}  # Llama 3.2 3B default
    
    vision_dim = mobilevit_info['num_features']
    llm_dim = llama_info['hidden_size']
    
    print(f"Creating projection layer:")
    print(f"  - Vision dim: {vision_dim}")
    print(f"  - LLM dim: {llm_dim}")
    
    # Create projector
    projector = VisionProjector(vision_dim, llm_dim)
    projector.eval()
    
    # Initialize with Xavier uniform for better convergence
    for module in projector.modules():
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
    
    # Create dummy input
    # Assuming global average pooled features from vision model
    dummy_input = torch.randn(1, vision_dim)
    
    print("\nExporting projector...")
    
    with torch.no_grad():
        # Test forward pass
        output = projector(dummy_input)
        print(f"  - Input shape: {dummy_input.shape}")
        print(f"  - Output shape: {output.shape}")
        
        # Export
        exported_program = export(projector, (dummy_input,))
    
    print("Converting to edge program...")
    edge_program = to_edge(exported_program)
    
    print("Saving to .pte format...")
    edge_program.to_executorch().save("projector.pte")
    
    print("✓ Projector exported to projector.pte")
    
    # Save projector weights separately for fine-tuning
    torch.save(projector.state_dict(), 'projector_weights.pt')
    print("✓ Projector weights saved to projector_weights.pt")
    
    # Save projector info
    projector_info = {
        'vision_dim': vision_dim,
        'llm_dim': llm_dim
    }
    torch.save(projector_info, 'projector_info.pt')
    print("✓ Projector info saved to projector_info.pt")
    
    return projector_info

if __name__ == "__main__":
    try:
        info = export_projector()
        print("\nExport successful!")
        print("\nNote: The projector is randomly initialized.")
        print("For production use, you should:")
        print("  1. Fine-tune the projector on vision-language pairs")
        print("  2. Re-export after training")
    except Exception as e:
        print(f"Error during export: {e}")
        import traceback
        traceback.print_exc()