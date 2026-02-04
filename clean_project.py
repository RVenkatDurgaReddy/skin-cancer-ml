
import os
import glob

def clean_project():
    print("🧹 Cleaning up previous results...")
    
    # Files to remove
    patterns = [
        "*.pth",           # Checkpoints
        "*.png",           # Old plots
        "history_*.csv",   # Old logs
        "model_checkpoint.pth" # Legacy name
    ]
    
    count = 0
    for pattern in patterns:
        for f in glob.glob(pattern):
            try:
                os.remove(f)
                print(f"   Deleted: {f}")
                count += 1
            except Exception as e:
                print(f"   Error deleting {f}: {e}")
                
    print(f"✨ Cleanup Complete. Removed {count} files.")
    print("   You are ready for a fresh training run!")

if __name__ == "__main__":
    clean_project()
