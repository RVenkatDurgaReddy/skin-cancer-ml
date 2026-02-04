
import os
import sys
import torch
import numpy as np
from sklearn.metrics import accuracy_score, classification_report

# Add project root to path
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.append(project_root)

from src.model import create_model
from src.dataset import get_dataloaders

def ensemble_predict(data_dir, hybrid_ckpt, densenet_ckpt, batch_size=32, use_dummy_data=False, device='cuda'):
    # Determine Device (with smoke test for RTX 50 series compatibility)
    req_device = device
    if req_device == 'cuda' and torch.cuda.is_available():
        try:
            # Smoke test: Try a tiny operation on GPU
            t = torch.tensor([1.0]).cuda()
            _ = t * 2
            device = torch.device("cuda")
            print(f"✅ Device: CUDA (GPU) is working.")
        except RuntimeError as e:
            print(f"\n⚠️  WARNING: CUDA is available but failed the smoke test.")
            print(f"   Error: {e}")
            print(f"   Falling back to CPU to prevent crash.")
            device = torch.device("cpu")
    else:
        device = torch.device(req_device)
        print(f"🚀 Ensemble Inference on Device: {device}")
    
    # 1. Load Data
    # We only need validation loader
    _, val_loader = get_dataloaders(data_dir, batch_size=batch_size, use_dummy_data=use_dummy_data)
    
    # 2. Load Models
    print(f"Loading Hybrid ViT from {hybrid_ckpt}...")
    model_a = create_model('hybrid_vit', num_classes=7).to(device)
    model_a.load_state_dict(torch.load(hybrid_ckpt, map_location=device))
    model_a.eval()
    
    print(f"Loading DenseNet201 from {densenet_ckpt}...")
    model_b = create_model('densenet201', num_classes=7).to(device)
    model_b.load_state_dict(torch.load(densenet_ckpt, map_location=device))
    model_b.eval()
    
    all_preds_a = []
    all_preds_b = []
    all_labels = []
    
    print("running inference...")
    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            
            # Model A Prediction (Softmax)
            logits_a = model_a(images)
            probs_a = torch.softmax(logits_a, dim=1)
            all_preds_a.append(probs_a.cpu().numpy())
            
            # Model B Prediction (Softmax)
            logits_b = model_b(images)
            probs_b = torch.softmax(logits_b, dim=1)
            all_preds_b.append(probs_b.cpu().numpy())
            
            all_labels.extend(labels.numpy())
            
    # 3. Soft Voting (Averaging)
    probs_a = np.concatenate(all_preds_a)
    probs_b = np.concatenate(all_preds_b)
    
    # Simple Average (50/50 weight)
    # You can tune this (e.g., 0.6 * A + 0.4 * B) if one model is much better
    ensemble_probs = (probs_a + probs_b) / 2
    ensemble_preds = np.argmax(ensemble_probs, axis=1)
    
    # 4. Evaluation
    acc = accuracy_score(all_labels, ensemble_preds)
    print("------------------------------------------------")
    print(f"🏆 ENSEMBLE ACCURACY: {acc*100:.2f}%")
    print("------------------------------------------------")
    
    class_names = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']
    print(classification_report(all_labels, ensemble_preds, target_names=class_names, zero_division=0))

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description='Ensemble Prediction Script')
    # Fix: User has data in root, not ./data
    default_data_dir = project_root
    parser.add_argument('--data_dir', type=str, default=default_data_dir, help='Path to dataset')
    parser.add_argument('--hybrid_ckpt', type=str, default='hybrid_vit_checkpoint.pth', help='Path to Hybrid ViT checkpoint')
    parser.add_argument('--densenet_ckpt', type=str, default='densenet201_checkpoint.pth', help='Path to DenseNet checkpoint')
    parser.add_argument('--dummy_data', action='store_true', help='Use dummy data for testing')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu', help='Device to use (cuda/cpu)')
    
    args = parser.parse_args()
    
    # Check if files exist
    if not args.dummy_data:
        if not os.path.exists(args.hybrid_ckpt):
            print(f"❌ Error: Hybrid checkpoint not found at {args.hybrid_ckpt}. Train it first!")
            sys.exit(1)
        if not os.path.exists(args.densenet_ckpt):
            print(f"❌ Error: DenseNet checkpoint not found at {args.densenet_ckpt}. Train it first!")
            sys.exit(1)
        
    ensemble_predict(args.data_dir, args.hybrid_ckpt, args.densenet_ckpt, use_dummy_data=args.dummy_data, device=args.device)
