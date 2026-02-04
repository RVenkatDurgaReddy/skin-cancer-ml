
import os
import sys
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import torch
import cv2
from PIL import Image
from torchvision import transforms
from sklearn.metrics import roc_curve, auc
from tqdm import tqdm

# Add project root to path
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.append(project_root)

from src.model import create_model
from src.dataset import get_dataloaders

# Constants
CLASS_NAMES = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']
LABELS = ['Actinic', 'BCC', 'Benign Keratosis', 'Dermatofibroma', 'Melanoma', 'Nevi', 'Vascular']

def generate_class_distribution():
    print("Generating Class Distribution Plot...")
    csv_path = os.path.join(project_root, 'HAM10000_metadata.csv')
    if not os.path.exists(csv_path):
        print("Metadata CSV not found. Skipping distribution plot.")
        return

    df = pd.read_csv(csv_path)
    counts = df['dx'].value_counts()
    
    # Map abbreviation to full names
    mapping = {
        'nv': 'Melanocytic nevi',
        'mel': 'Melanoma',
        'bkl': 'Benign keratosis',
        'bcc': 'Basal cell carcinoma',
        'akiec': 'Actinic keratoses',
        'vasc': 'Vascular lesions',
        'df': 'Dermatofibroma'
    }
    
    plt.figure(figsize=(10, 6))
    colors = sns.color_palette("viridis", len(counts))
    sns.barplot(x=counts.index.map(mapping), y=counts.values, palette=colors)
    plt.title('HAM10000 Dataset: Class Distribution', fontsize=14)
    plt.xlabel('Lesion Type', fontsize=12)
    plt.ylabel('Number of Images', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(os.path.join(project_root, 'class_distribution.png'), dpi=300)
    print("Saved class_distribution.png")

def generate_augmentation_collage():
    print("Generating Augmentation Collage...")
    # Find a sample image
    sample_img_path = None
    possible_folders = ["HAM10000_images_part_1", "HAM10000_images_part_2"]
    for folder in possible_folders:
        dir_path = os.path.join(project_root, folder)
        if os.path.exists(dir_path):
            files = [f for f in os.listdir(dir_path) if f.endswith('.jpg')]
            if files:
                sample_img_path = os.path.join(dir_path, files[0])
                break
    
    if not sample_img_path:
        print("No sample image found for augmentation collage.")
        return

    img = Image.open(sample_img_path).convert('RGB')
    
    # Define augmentations (matching dataset.py)
    augmentations = [
        ("Original", transforms.Resize((224,224))),
        ("Horizontal Flip", transforms.Compose([transforms.Resize((224,224)), transforms.RandomHorizontalFlip(p=1.0)])),
        ("Vertical Flip", transforms.Compose([transforms.Resize((224,224)), transforms.RandomVerticalFlip(p=1.0)])),
        ("Rotation 20°", transforms.Compose([transforms.Resize((224,224)), transforms.RandomRotation(20)])),
        ("Color Jitter", transforms.Compose([transforms.Resize((224,224)), transforms.ColorJitter(brightness=0.3, contrast=0.3)])),
        ("Grayscale", transforms.Compose([transforms.Resize((224,224)), transforms.Grayscale(num_output_channels=3)])),
    ]
    
    plt.figure(figsize=(12, 8))
    for i, (name, aug) in enumerate(augmentations):
        plt.subplot(2, 3, i+1)
        aug_img = aug(img)
        plt.imshow(aug_img)
        plt.title(name)
        plt.axis('off')
    
    plt.suptitle("Data Augmentation Techniques", fontsize=16)
    plt.tight_layout()
    plt.savefig(os.path.join(project_root, 'augmentation_collage.png'), dpi=300)
    print("Saved augmentation_collage.png")

def generate_model_comparison():
    print("Generating Model Comparison Plot...")
    history_hybrid = os.path.join(project_root, 'history_hybrid_vit.csv')
    history_densenet = os.path.join(project_root, 'history_densenet201.csv')
    
    if not os.path.exists(history_hybrid) or not os.path.exists(history_densenet):
        print("One or more history files missing. Skipping comparison.")
        return
        
    df_h = pd.read_csv(history_hybrid)
    df_d = pd.read_csv(history_densenet)
    
    # Get last epoch accuracy
    acc_h = df_h['val_acc'].iloc[-1]
    acc_d = df_d['val_acc'].iloc[-1]
    
    plt.figure(figsize=(8, 6))
    models = ['DenseNet-201 (Baseline)', 'Hybrid ViT-CNN (Ours)']
    accuracies = [acc_d, acc_h]
    
    bars = plt.bar(models, accuracies, color=['#3498db', '#e74c3c'])
    plt.ylim(0, 100)
    plt.ylabel('Validation Accuracy (%)')
    plt.title('Performance Comparison: Hybrid vs. Baseline')
    
    # Add values on top of bars
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval + 2, f'{yval:.2f}%', ha='center', va='bottom', fontweight='bold')
    
    plt.savefig(os.path.join(project_root, 'model_comparison.png'), dpi=300)
    print("Saved model_comparison.png")

def generate_roc_curves():
    print("Generating ROC-AUC Curves...")
    model_path = os.path.join(project_root, "hybrid_vit_checkpoint.pth")
    if not os.path.exists(model_path):
        print("Model checkpoint not found. Skipping ROC curves.")
        return
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = create_model('hybrid_vit', num_classes=7).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    
    _, val_loader = get_dataloaders(project_root, batch_size=32)
    
    all_probs = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in tqdm(val_loader, desc="Calculating ROC"):
            images = images.to(device)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            all_probs.extend(probs.cpu().numpy())
            all_labels.extend(labels.numpy())
    
    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)
    
    plt.figure(figsize=(10, 8))
    
    for i in range(len(CLASS_NAMES)):
        fpr, tpr, _ = roc_curve(all_labels == i, all_probs[:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, lw=2, label=f'{LABELS[i]} (AUC = {roc_auc:0.2f})')
        
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) by Class')
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.savefig(os.path.join(project_root, 'roc_curves.png'), dpi=300)
    print("Saved roc_curves.png")

if __name__ == "__main__":
    generate_class_distribution()
    generate_augmentation_collage()
    generate_model_comparison()
    generate_roc_curves()
    
    # Note: Grad-CAM heatmap should be run separately using src/explainability.py 
    # to avoid complex library conflicts in one script.
    print("\nAll standard visuals generated!")
    print("To generate the Grad-CAM Heatmap, run: python src/explainability.py")
