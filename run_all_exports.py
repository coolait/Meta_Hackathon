"""
Master script to run all export scripts in sequence
Run this to export all models to .pte format
"""
import os
import sys

def main():
    print("="*60)
    print("EXPORTING ALL MODELS TO EXECUTORCH .PTE FORMAT")
    print("="*60 + "\n")
    
    # Change to Model Deploy directory
    os.chdir("Model Deploy")
    
    scripts = [
        "export_mobilevit.py",
        "export_projector.py",
        "export_llama.py"
    ]
    
    for i, script in enumerate(scripts, 1):
        print(f"\n{'='*60}")
        print(f"STEP {i}/{len(scripts)}: Running {script}")
        print(f"{'='*60}\n")
        
        # Set UTF-8 encoding for Windows
        os.environ['PYTHONIOENCODING'] = 'utf-8'
        
        # Run script
        exit_code = os.system(f"{sys.executable} {script}")
        
        if exit_code != 0:
            print(f"\nWarning: {script} exited with code {exit_code}")
            response = input("Continue anyway? (y/n): ")
            if response.lower() != 'y':
                print("Export cancelled.")
                return
    
    print("\n" + "="*60)
    print("ALL EXPORTS COMPLETE")
    print("="*60)
    print("\nGenerated files:")
    print("  - mobilevit_s.pte")
    print("  - projector.pte")
    print("  - llama32_3b_int8.pte")
    print("  - mobilevit_info.pt")
    print("  - llama_info.pt")
    print("  - projector_info.pt")
    print("  - projector_weights.pt")
    print("\nThese files are ready for Android deployment!")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nExport cancelled by user")
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()

