
import os
import sys
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from tqdm import tqdm
import cv2

# Add project root to path
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.append(project_root)

from src.model import create_model
from src.dataset import get_dataloaders

# Constants
CLASS_NAMES = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']
LABELS = ['Actinic', 'BCC', 'Benign Keratosis', 'Dermatofibroma', 'Melanoma', 'Nevi', 'Vascular']

def generate_tsne_plot():
    print("Generating T-SNE Clustering Visualization (this may take a few minutes)...")
    model_path = os.path.join(project_root, "hybrid_vit_checkpoint.pth")
    if not os.path.exists(model_path):
        print("Model checkpoint not found. Skipping T-SNE.")
        return

    # Device detection
    if torch.cuda.is_available():
        try:
            t = torch.tensor([1.0]).cuda()
            _ = t * 2
            device = torch.device("cuda")
        except RuntimeError:
            device = torch.device("cpu")
    else:
        device = torch.device("cpu")

    # Load Model
    model = create_model('hybrid_vit', num_classes=7).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # We want to extract the features before the final classifier
    # In our HybridViTCNN, the features are the output of the transformer encoder pooled
    
    features = []
    labels_list = []
    
    _, val_loader = get_dataloaders(project_root, batch_size=32)
    
    # 1. Extract Features (Limit to 1000 samples for speed)
    max_samples = 1000
    count = 0
    print(f"Extracting features from {max_samples} validation samples...")
    
    with torch.no_grad():
        for imgs, lbls in tqdm(val_loader):
            imgs = imgs.to(device)
            # We need to manually run the forward pass up to the pooling
            # Step-by-step from model.py:
            cnn_feats = model.cnn_backbone(imgs)
            x = cnn_feats[-1]
            x = model.projection(x)
            b, c, h, w = x.shape
            x = x.flatten(2).transpose(1, 2)
            x = model.transformer_encoder(x)
            pooled_features = x.mean(dim=1) # The 768-dim vector
            
            features.append(pooled_features.cpu().numpy())
            labels_list.append(lbls.numpy())
            
            count += imgs.size(0)
            if count >= max_samples:
                break
                
    features = np.concatenate(features)
    labels_list = np.concatenate(labels_list)

    # 2. Run T-SNE
    print("Running T-SNE dimensionality reduction...")
    tsne = TSNE(n_components=2, random_state=42, perplexity=30, n_iter=1000)
    features_2d = tsne.fit_transform(features)

    # 3. Plot
    plt.figure(figsize=(12, 10))
    df_tsne = pd.DataFrame({
        'x': features_2d[:, 0],
        'y': features_2d[:, 1],
        'Label': [LABELS[l] for l in labels_list]
    })
    
    sns.scatterplot(data=df_tsne, x='x', y='y', hue='Label', palette='hls', alpha=0.7, s=60)
    plt.title('T-SNE Visualization: How the AI Clusters Different Disease Types', fontsize=16)
    plt.xlabel('Dimension 1', fontsize=12)
    plt.ylabel('Dimension 2', fontsize=12)
    plt.legend(bbox_to_anchor=(1.05, 1), loc=2, borderaxespad=0.)
    plt.tight_layout()
    plt.savefig(os.path.join(project_root, 'tsne_clustering.png'), dpi=300)
    print("Saved tsne_clustering.png")

def generate_error_gallery():
    print("Generating Error / Failure Gallery (Analyzing False Negatives)...")
    model_path = os.path.join(project_root, "hybrid_vit_checkpoint.pth")
    if not os.path.exists(model_path):
        return

    # Use CPU for image extraction gallery
    device = torch.device("cpu")

    model = create_model('hybrid_vit', num_classes=7).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # Get raw validation data (no oversampling/sampler for this)
    from src.dataset import HAM10000Dataset
    from torchvision import transforms
    from sklearn.model_selection import train_test_split
    
    csv_path = os.path.join(project_root, 'HAM10000_metadata.csv')
    df = pd.read_csv(csv_path)
    label_to_idx = {'akiec': 0, 'bcc': 1, 'bkl': 2, 'df': 3, 'mel': 4, 'nv': 5, 'vasc': 6}
    df['label_idx'] = df['dx'].map(label_to_idx)
    
    # helper to find image paths (logic from dataset.py) 
    image_paths = {}
    for d in ["HAM10000_images_part_1", "HAM10000_images_part_2"]:
        full_d = os.path.join(project_root, d)
        if os.path.exists(full_d):
            for f in os.listdir(full_d):
                if f.endswith('.jpg'):
                    image_paths[os.path.splitext(f)[0]] = os.path.join(full_d, f)
    df['path'] = df['image_id'].map(image_paths)
    df = df.dropna(subset=['path'])
    
    _, val_df = train_test_split(df, test_size=0.2, stratify=df['label_idx'], random_state=42)
    
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_dataset = HAM10000Dataset(val_df, transform=val_transform)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=1, shuffle=False)

    failures = []
    # Find up to 6 interesting failures (specifically missed Melanomas)
    for i, (img, lbl) in enumerate(val_loader):
        with torch.no_grad():
            output = model(img)
            pred = output.argmax(dim=1).item()
            actual = lbl.item()
            
            if pred != actual:
                # Store if it was supposed to be melanoma or actinic (dangerous misses)
                priority = 10 if actual == 4 else 1 
                # Load original image for plotting
                orig_path = val_df.iloc[i]['path']
                failures.append({
                    'path': orig_path,
                    'pred': LABELS[pred],
                    'actual': LABELS[actual],
                    'priority': priority
                })
        if len(failures) > 200: break # stop after 200 items to filter
        
    # Sort by priority and take top 6
    failures.sort(key=lambda x: x['priority'], reverse=True)
    top_failures = failures[:6]
    
    if not top_failures:
        print("No errors found in validation set (Impressive!).")
        return

    plt.figure(figsize=(12, 8))
    for i, fail in enumerate(top_failures):
        plt.subplot(2, 3, i+1)
        img = plt.imread(fail['path'])
        plt.imshow(img)
        plt.title(f"Acutal: {fail['actual']}\nPredicted: {fail['pred']}", color='red', weight='bold')
        plt.axis('off')
    
    plt.suptitle("Analysis of Critical Failures: What the AI Still Struggles With", fontsize=16)
    plt.tight_layout()
    plt.savefig(os.path.join(project_root, 'failure_analysis.png'), dpi=300)
    print("Saved failure_analysis.png")

if __name__ == "__main__":
    generate_tsne_plot()
    generate_error_gallery()
    print("\nAdvanced visuals complete!")
