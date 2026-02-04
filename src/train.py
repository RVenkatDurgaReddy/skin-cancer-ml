import torch
import torch.nn as nn
import torch.optim as optim
import sys
import os
import argparse
from tqdm import tqdm
import csv

# Add project root to path to allow imports
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.append(project_root)

from src.model import create_model
from src.dataset import get_dataloaders
import torch.nn.functional as F
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np

class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha # Tensor of weights
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        # inputs: [N, C] - logits
        # targets: [N] - class indices
        CE_loss = F.cross_entropy(inputs, targets, reduction='none', weight=self.alpha)
        pt = torch.exp(-CE_loss)
        F_loss = ((1 - pt) ** self.gamma) * CE_loss

        if self.reduction == 'mean':
            return torch.mean(F_loss)
        elif self.reduction == 'sum':
            return torch.sum(F_loss)
        else:
            return F_loss

def train_model(args):
    # Determine Device (with smoke test for RTX 50 series compatibility)
    req_device = args.device
    if req_device == 'cuda' and torch.cuda.is_available():
        try:
            # Smoke test: Try a tiny operation on GPU
            # This catches "no kernel image is available" errors for new GPUs (sm_120)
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
        print(f"Device: {device}")

    # Initialize Model using Factory
    model = create_model(args.model_type, num_classes=7).to(device)
    print(f"🏗️  Model Architecture: {args.model_type}")
    
    # Resume from checkpoint if requested based on model type
    ckpt_name = f"{args.model_type}_checkpoint.pth"
    checkpoint_path = os.path.join(project_root, ckpt_name)
    if args.resume and os.path.exists(checkpoint_path):
        print(f"🔄 Resuming training from checkpoint: {checkpoint_path}")
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    elif args.resume:
        print(f"Resume requested but checkpoint not found at {checkpoint_path}. Starting from scratch.")
    
    # Hyperparameters with Focal Loss
    # Gamma=2.0 is standard.
    # We do NOT use class weights (alpha) here because we are using WeightedRandomSampler
    # in the DataLoader, which ensures each batch is already balanced locally.
    # Applying weights again would penalize the majority class too heavily ("double correction").
    criterion = FocalLoss(alpha=None, gamma=2.0)
    optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate)
    
    # Learning Rate Scheduler
    # Reduce LR by factor of 0.1 if validation loss doesn't improve for 3 epochs
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=3)
    
    # Data Loaders
    try:
        train_loader, val_loader = get_dataloaders(
            args.data_dir, 
            batch_size=args.batch_size, 
            use_dummy_data=args.dummy_data
        )
    except Exception as e:
        print(f"Error loading data: {e}")
        return
    
    print("Model and Data Loaded Successfully. Starting Training Loop...")
    
    # Initialize Log File
    log_filename = f"history_{args.model_type}.csv"
    log_path = os.path.join(project_root, log_filename)
    with open(log_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['epoch', 'train_loss', 'train_acc', 'val_loss', 'val_acc'])
    print(f"📄 Logging training history to {log_filename}")
    
    for epoch in range(args.epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        loop = tqdm(train_loader, desc=f"Epoch [{epoch+1}/{args.epochs}]", leave=True)
        
        for images, labels in loop:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            loop.set_postfix(loss=loss.item())
        
        epoch_loss = running_loss / len(train_loader)
        epoch_acc = 100 * correct / total
        print(f"--- Epoch [{epoch+1}/{args.epochs}] Complete. Avg Loss: {epoch_loss:.4f}, Train Acc: {epoch_acc:.2f}% ---")
        
        # Validation Step
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        
        # Step Scheduler
        scheduler.step(val_loss)
        
        # Save Checkpoint
        save_path = os.path.join(project_root, ckpt_name)
        torch.save(model.state_dict(), save_path)
        print(f"Checkpoint saved to {ckpt_name}.")
        
        # Log to CSV
        with open(log_path, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([epoch+1, epoch_loss, epoch_acc, val_loss, val_acc])

    print(f"Training Complete. Model saved to {save_path}")

def validate(model, loader, criterion, device):
    model.eval()
    val_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            val_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
    avg_loss = val_loss/len(loader)
    avg_acc = 100 * correct / total
    
    print(f"Validation Set: Avg Loss: {avg_loss:.4f}, Accuracy: {avg_acc:.2f}%")
    
    # Detailed Class-wise Report
    class_names = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']
    print("\nDetailed Classification Report:")
    print(classification_report(all_labels, all_preds, target_names=class_names, zero_division=0))
    
    return avg_loss, avg_acc

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train Hybrid ViT-CNN on HAM10000')
    parser.add_argument('--data_dir', type=str, default=project_root, help='Path to dataset directory containing CSV and image folders')
    parser.add_argument('--epochs', type=int, default=15, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--learning_rate', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--dummy_data', action='store_true', help='Use dummy random data for testing')
    parser.add_argument('--resume', action='store_true', help='Resume training from the last checkpoint')
    parser.add_argument('--model_type', type=str, default='hybrid_vit', choices=['hybrid_vit', 'densenet201'], help='Model architecture to train')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu', help='Device to use (cuda/cpu)')
    
    args = parser.parse_args()
    
    train_model(args)
