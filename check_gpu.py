import torch
import sys

print(f"Python Version: {sys.version}")
print(f"PyTorch Version: {torch.__version__}")
try:
    print(f"CUDA Is Available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA Device Count: {torch.cuda.device_count()}")
        print(f"Current Device Name: {torch.cuda.get_device_name(0)}")
    else:
        print("CUDA is NOT available. This PyTorch installation is likely CPU-only.")
except Exception as e:
    print(f"Error checking CUDA: {e}")
